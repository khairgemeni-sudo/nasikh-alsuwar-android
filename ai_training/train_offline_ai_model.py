#!/usr/bin/env python3
"""
Trains the upgraded On-Device Offline AI Model (Nasikh-Offline-AI-v3) for Android:
1. VisionStrategyMLP (10 -> 32 -> 16 -> 6): Deep 2-hidden-layer neural classifier
   predicting the optimal pre-OCR image enhancement pipeline:
   (Clean Document, Dark Mode Screenshot, Low-Light Camera, Blurry Small Text,
    Noisy Paper Photo, Mixed UI Screenshot).
2. TextQualityMLP (10 -> 24 -> 12 -> 2): Deep 2-hidden-layer neural classifier
   that keeps short Arabic/English UI labels and single/short numbers while
   filtering out pure symbol/punctuation junk and ultra-low-confidence specks.
3. Expanded Arabic (380) & English (320) Bigram Language Models + Arabic OCR repair map.

Exports trained weights directly to:
  app/src/main/assets/ai_model/nasikh_offline_ai_v3.json
"""

import json
import math
import os
import random
from collections import Counter

random.seed(2026)


def relu(x):
    return x if x > 0.0 else 0.0


def softmax(logits):
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


class DeepMLP:
    """Two-hidden-layer neural network (in -> h1 -> h2 -> out) with He init & ReLU."""

    def __init__(self, in_dim, h1_dim, h2_dim, out_dim):
        self.dims = [in_dim, h1_dim, h2_dim, out_dim]
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(self.dims[:-1], self.dims[1:]):
            std = math.sqrt(2.0 / fan_in)
            self.weights.append(
                [[random.gauss(0.0, std) for _ in range(fan_in)] for _ in range(fan_out)]
            )
            self.biases.append([0.0] * fan_out)

    def forward(self, x):
        activations = [x]
        zs = []
        cur = x
        for layer_idx, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = [
                sum(W[o][i] * cur[i] for i in range(len(cur))) + b[o]
                for o in range(len(W))
            ]
            zs.append(z)
            if layer_idx < len(self.weights) - 1:
                cur = [relu(v) for v in z]
            else:
                cur = softmax(z)
            activations.append(cur)
        return zs, activations

    def predict(self, x):
        _, acts = self.forward(x)
        probs = acts[-1]
        best = max(range(len(probs)), key=lambda i: probs[i])
        return best, probs

    def train(self, dataset, epochs=42, lr=0.035, l2=1e-4):
        num_layers = len(self.weights)
        for epoch in range(epochs):
            random.shuffle(dataset)
            cur_lr = lr * (0.95 ** epoch)
            for x, y in dataset:
                zs, acts = self.forward(x)
                probs = acts[-1]
                delta = [probs[o] - (1.0 if o == y else 0.0) for o in range(len(probs))]

                for layer_idx in range(num_layers - 1, -1, -1):
                    W = self.weights[layer_idx]
                    b = self.biases[layer_idx]
                    a_prev = acts[layer_idx]

                    if layer_idx > 0:
                        prev_len = len(a_prev)
                        z_prev = zs[layer_idx - 1]
                        next_delta = [
                            (
                                sum(W[o][i] * delta[o] for o in range(len(delta)))
                                if z_prev[i] > 0.0
                                else 0.0
                            )
                            for i in range(prev_len)
                        ]
                    else:
                        next_delta = None

                    for o in range(len(W)):
                        d_o = delta[o]
                        b[o] -= cur_lr * d_o
                        row = W[o]
                        for i in range(len(a_prev)):
                            row[i] -= cur_lr * (d_o * a_prev[i] + l2 * row[i])

                    if next_delta is not None:
                        delta = next_delta

    def evaluate(self, dataset):
        correct = 0
        for x, y in dataset:
            pred, _ = self.predict(x)
            if pred == y:
                correct += 1
        return correct / max(1, len(dataset))

    def to_dict(self):
        return {
            "dims": self.dims,
            "layers": [
                {
                    "w": [[round(v, 5) for v in row] for row in W],
                    "b": [round(v, 5) for v in b],
                }
                for W, b in zip(self.weights, self.biases)
            ],
        }


def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def generate_vision_dataset(n_per_class=750):
    """
    10 features:
      [mean_lum, std_lum, dark_ratio, bright_ratio, p10, p90,
       contrast_span, edge_sharpness, noise_level, size_norm]
    6 classes:
      0: CLEAN_DOCUMENT
      1: DARK_MODE_SCREENSHOT
      2: LOW_LIGHT_CAMERA
      3: BLURRY_SMALL_TEXT
      4: NOISY_PAPER_PHOTO
      5: MIXED_UI_SCREENSHOT
    """
    data = []
    for _ in range(n_per_class):
        # 0: CLEAN_DOCUMENT (mostly bright background with dark text)
        mean_l = clamp(random.gauss(0.86, 0.06), 0.72, 0.99)
        p10 = clamp(random.gauss(0.22, 0.09), 0.02, 0.48)
        p90 = clamp(random.gauss(0.96, 0.03), 0.86, 1.0)
        data.append(([
            mean_l,
            clamp(random.gauss(0.20, 0.05), 0.08, 0.34),
            clamp(random.gauss(0.06, 0.03), 0.01, 0.13),
            clamp(random.gauss(0.84, 0.07), 0.70, 0.98),
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.70, 0.12), 0.44, 0.96),
            clamp(random.gauss(0.10, 0.05), 0.01, 0.24),
            clamp(random.gauss(0.78, 0.15), 0.48, 1.0),
        ], 0))

        # 1: DARK_MODE_SCREENSHOT (mostly dark background with bright text)
        mean_l = clamp(random.gauss(0.16, 0.07), 0.02, 0.32)
        p10 = clamp(random.gauss(0.05, 0.03), 0.0, 0.14)
        p90 = clamp(random.gauss(0.62, 0.18), 0.22, 0.92)
        data.append(([
            mean_l,
            clamp(random.gauss(0.20, 0.07), 0.06, 0.36),
            clamp(random.gauss(0.82, 0.09), 0.62, 0.98),
            clamp(random.gauss(0.07, 0.04), 0.0, 0.18),
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.66, 0.14), 0.34, 0.96),
            clamp(random.gauss(0.09, 0.05), 0.01, 0.22),
            clamp(random.gauss(0.75, 0.16), 0.40, 1.0),
        ], 1))

        # 2: LOW_LIGHT_CAMERA (dim gray, compressed dynamic range)
        mean_l = clamp(random.gauss(0.40, 0.08), 0.22, 0.56)
        p10 = clamp(random.gauss(0.22, 0.06), 0.08, 0.38)
        p90 = clamp(random.gauss(0.56, 0.08), 0.38, 0.72)
        data.append(([
            mean_l,
            clamp(random.gauss(0.11, 0.03), 0.04, 0.20),
            clamp(random.gauss(0.32, 0.10), 0.10, 0.54),
            clamp(random.gauss(0.07, 0.05), 0.0, 0.20),
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.36, 0.11), 0.14, 0.62),
            clamp(random.gauss(0.35, 0.09), 0.18, 0.56),
            clamp(random.gauss(0.68, 0.18), 0.35, 1.0),
        ], 2))

        # 3: BLURRY_SMALL_TEXT (low sharpness and/or small resolution)
        mean_l = clamp(random.gauss(0.68, 0.13), 0.42, 0.92)
        p10 = clamp(random.gauss(0.34, 0.10), 0.16, 0.56)
        p90 = clamp(random.gauss(0.84, 0.08), 0.65, 0.96)
        data.append(([
            mean_l,
            clamp(random.gauss(0.15, 0.05), 0.06, 0.28),
            clamp(random.gauss(0.13, 0.07), 0.02, 0.32),
            clamp(random.gauss(0.54, 0.16), 0.25, 0.85),
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.18, 0.08), 0.03, 0.34),
            clamp(random.gauss(0.17, 0.08), 0.04, 0.34),
            clamp(random.gauss(0.28, 0.12), 0.08, 0.50),
        ], 3))

        # 4: NOISY_PAPER_PHOTO (speckled/textured paper, high noise)
        mean_l = clamp(random.gauss(0.66, 0.11), 0.44, 0.88)
        p10 = clamp(random.gauss(0.24, 0.09), 0.06, 0.42)
        p90 = clamp(random.gauss(0.86, 0.08), 0.68, 0.97)
        data.append(([
            mean_l,
            clamp(random.gauss(0.21, 0.06), 0.10, 0.36),
            clamp(random.gauss(0.18, 0.09), 0.05, 0.38),
            clamp(random.gauss(0.49, 0.15), 0.20, 0.80),
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.55, 0.13), 0.32, 0.86),
            clamp(random.gauss(0.68, 0.12), 0.46, 0.96),
            clamp(random.gauss(0.72, 0.16), 0.40, 1.0),
        ], 4))

        # 5: MIXED_UI_SCREENSHOT (both dark/colored regions and bright cards, sharp & low noise)
        dark_r = clamp(random.uniform(0.14, 0.55))
        bright_r = clamp(random.uniform(0.25, min(0.72, 0.94 - dark_r)))
        mean_l = clamp(0.15 * dark_r + 0.88 * bright_r + 0.5 * (1.0 - dark_r - bright_r) + random.gauss(0.0, 0.04), 0.32, 0.78)
        p10 = clamp(random.gauss(0.10, 0.05), 0.01, 0.22)
        p90 = clamp(random.gauss(0.92, 0.05), 0.78, 0.99)
        data.append(([
            mean_l,
            clamp(random.gauss(0.32, 0.06), 0.20, 0.48),
            dark_r,
            bright_r,
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.76, 0.12), 0.48, 0.99),
            clamp(random.gauss(0.11, 0.05), 0.01, 0.25),
            clamp(random.gauss(0.78, 0.15), 0.45, 1.0),
        ], 5))

    return data


def generate_text_quality_dataset(n_per_class=1600):
    """
    10 features:
      [len_norm, alnum_ratio, arabic_ratio, latin_ratio, digit_ratio,
       symbol_ratio, tess_conf_norm, bigram_score, aspect_ratio_norm, word_count_norm]
    Classes:
      0: NOISE (pure punctuation/symbol junk or ultra-low-confidence non-alnum specks)
      1: VALID_TEXT (Arabic, English, mixed, numbers, short UI labels, short numbers)
    """
    data = []
    for _ in range(n_per_class):
        # 0: NOISE — strictly junk symbols or ultra-low-conf specks
        noise_type = random.choice(["symbols_junk", "ultra_low_conf_speck", "line_border"])
        if noise_type == "symbols_junk":
            data.append(([
                clamp(random.gauss(0.10, 0.07), 0.02, 0.32),
                clamp(random.gauss(0.12, 0.09), 0.0, 0.32),
                clamp(random.gauss(0.02, 0.03), 0.0, 0.12),
                clamp(random.gauss(0.07, 0.06), 0.0, 0.22),
                clamp(random.gauss(0.03, 0.04), 0.0, 0.12),
                clamp(random.gauss(0.86, 0.08), 0.65, 1.0),
                clamp(random.gauss(0.28, 0.16), 0.0, 0.60),
                clamp(random.gauss(0.10, 0.06), 0.0, 0.25),
                clamp(random.gauss(0.35, 0.25), 0.04, 0.95),
                clamp(random.gauss(0.10, 0.04), 0.05, 0.22),
            ], 0))
        elif noise_type == "ultra_low_conf_speck":
            data.append(([
                clamp(random.gauss(0.05, 0.03), 0.01, 0.14),
                clamp(random.gauss(0.24, 0.11), 0.0, 0.44),
                clamp(random.gauss(0.05, 0.05), 0.0, 0.18),
                clamp(random.gauss(0.15, 0.09), 0.0, 0.35),
                clamp(random.gauss(0.02, 0.03), 0.0, 0.10),
                clamp(random.gauss(0.76, 0.11), 0.56, 1.0),
                clamp(random.gauss(0.12, 0.06), 0.0, 0.24),
                clamp(random.gauss(0.12, 0.07), 0.0, 0.28),
                clamp(random.gauss(0.11, 0.06), 0.02, 0.28),
                clamp(random.gauss(0.10, 0.02), 0.08, 0.16),
            ], 0))
        else:
            data.append(([
                clamp(random.gauss(0.08, 0.05), 0.02, 0.24),
                clamp(random.gauss(0.18, 0.10), 0.0, 0.38),
                0.0,
                clamp(random.gauss(0.14, 0.09), 0.0, 0.32),
                0.0,
                clamp(random.gauss(0.82, 0.10), 0.65, 1.0),
                clamp(random.gauss(0.18, 0.08), 0.0, 0.34),
                clamp(random.gauss(0.09, 0.06), 0.0, 0.22),
                clamp(random.gauss(0.78, 0.16), 0.45, 1.0),
                clamp(random.gauss(0.10, 0.02), 0.08, 0.16),
            ], 0))

        # 1: VALID_TEXT — including short UI labels and single/short numbers!
        text_type = random.choice([
            "arabic", "english", "numbers", "mixed", "short_ui_label", "short_number"
        ])
        if text_type == "arabic":
            data.append(([
                clamp(random.gauss(0.45, 0.22), 0.08, 1.0),
                clamp(random.gauss(0.88, 0.08), 0.68, 1.0),
                clamp(random.gauss(0.82, 0.10), 0.55, 1.0),
                clamp(random.gauss(0.02, 0.03), 0.0, 0.12),
                clamp(random.gauss(0.04, 0.05), 0.0, 0.22),
                clamp(random.gauss(0.08, 0.06), 0.0, 0.24),
                clamp(random.gauss(0.72, 0.16), 0.35, 0.99),
                clamp(random.gauss(0.72, 0.15), 0.40, 0.99),
                clamp(random.gauss(0.55, 0.20), 0.18, 1.0),
                clamp(random.gauss(0.42, 0.24), 0.08, 1.0),
            ], 1))
        elif text_type == "english":
            data.append(([
                clamp(random.gauss(0.42, 0.22), 0.08, 1.0),
                clamp(random.gauss(0.88, 0.08), 0.68, 1.0),
                0.0,
                clamp(random.gauss(0.82, 0.10), 0.55, 1.0),
                clamp(random.gauss(0.05, 0.06), 0.0, 0.25),
                clamp(random.gauss(0.09, 0.06), 0.0, 0.24),
                clamp(random.gauss(0.78, 0.14), 0.38, 0.99),
                clamp(random.gauss(0.74, 0.14), 0.40, 0.99),
                clamp(random.gauss(0.52, 0.20), 0.18, 1.0),
                clamp(random.gauss(0.38, 0.22), 0.08, 1.0),
            ], 1))
        elif text_type == "numbers":
            data.append(([
                clamp(random.gauss(0.24, 0.14), 0.05, 0.65),
                clamp(random.gauss(0.86, 0.10), 0.62, 1.0),
                0.0,
                clamp(random.gauss(0.04, 0.05), 0.0, 0.18),
                clamp(random.gauss(0.82, 0.12), 0.55, 1.0),
                clamp(random.gauss(0.12, 0.08), 0.0, 0.32),
                clamp(random.gauss(0.76, 0.16), 0.35, 0.99),
                clamp(random.gauss(0.65, 0.15), 0.35, 0.95),
                clamp(random.gauss(0.38, 0.18), 0.12, 0.85),
                clamp(random.gauss(0.14, 0.10), 0.05, 0.45),
            ], 1))
        elif text_type == "short_ui_label":
            is_ar = random.random() < 0.5
            ar_r = clamp(random.gauss(0.85, 0.12), 0.60, 1.0) if is_ar else 0.0
            la_r = 0.0 if is_ar else clamp(random.gauss(0.85, 0.12), 0.60, 1.0)
            data.append(([
                clamp(random.uniform(0.04, 0.15)),
                clamp(random.uniform(0.72, 1.0)),
                ar_r,
                la_r,
                clamp(random.gauss(0.06, 0.08), 0.0, 0.25),
                clamp(random.gauss(0.06, 0.06), 0.0, 0.22),
                clamp(random.uniform(0.35, 0.98)),
                clamp(random.gauss(0.62, 0.18), 0.28, 0.96),
                clamp(random.uniform(0.08, 0.35)),
                0.10,
            ], 1))
        elif text_type == "short_number":
            # Single digits, badges, "5", "6", "4K", "99%", "$12"
            data.append(([
                clamp(random.uniform(0.02, 0.12)),
                clamp(random.uniform(0.70, 1.0)),
                0.0,
                clamp(random.gauss(0.12, 0.15), 0.0, 0.45),
                clamp(random.uniform(0.55, 1.0)),
                clamp(random.gauss(0.08, 0.08), 0.0, 0.28),
                clamp(random.uniform(0.35, 0.98)),
                clamp(random.gauss(0.65, 0.08), 0.45, 0.80),
                clamp(random.uniform(0.08, 0.35)),
                0.10,
            ], 1))
        else:
            data.append(([
                clamp(random.gauss(0.52, 0.22), 0.12, 1.0),
                clamp(random.gauss(0.86, 0.08), 0.66, 1.0),
                clamp(random.gauss(0.45, 0.15), 0.18, 0.72),
                clamp(random.gauss(0.24, 0.12), 0.08, 0.52),
                clamp(random.gauss(0.16, 0.10), 0.04, 0.42),
                clamp(random.gauss(0.10, 0.06), 0.0, 0.24),
                clamp(random.gauss(0.74, 0.15), 0.36, 0.99),
                clamp(random.gauss(0.70, 0.15), 0.38, 0.98),
                clamp(random.gauss(0.60, 0.20), 0.20, 1.0),
                clamp(random.gauss(0.46, 0.22), 0.12, 1.0),
            ], 1))

    return data


def train_language_models():
    arabic_corpus = """
    بسم الله الرحمن الرحيم السلام عليكم ورحمة الله وبركاته مرحبا بكم في تطبيق ناسخ الصور الذكي
    استخراج النصوص العربية والإنجليزية والأرقام من الصور والشاشة بدون إنترنت بدقة عالية جدا
    رقم الهاتف العنوان التاريخ الوقت المبلغ الإجمالي الفاتورة الحساب البنكي التحويل المالي الرصيد
    الجمهورية اليمنية صنعاء عدن تعز حضرموت المملكة العربية السعودية الرياض جدة مكة المدينة
    الإمارات العربية المتحدة دبي أبوظبي مصر القاهرة الأردن عمان الكويت قطر البحرين المغرب تونس الجزائر
    الاسم الكامل رقم الهوية الوطنية جواز السفر تاريخ الميلاد تاريخ الانتهاء الجهة المصدرة الجنسية
    شركة مؤسسة مكتب مركز جامعة كلية مدرسة مستشفى صيدلية مطعم فندق متجر سوق إلكتروني بنك مصرف
    الطلب رقم تفاصيل الدفع السعر الإجمالي الضريبة الخصم الشحن التوصيل المجاني الفاتورة الضريبية
    اللغة العربية والإنجليزية قراءة النصوص بوضوح وسرعة فائقة نسخ ولصق ومشاركة فورية
    إعدادات التطبيق الحفظ التلقائي البحث السريع التحديث الجديد الإصدار الحديث الوضع الليلي
    الذكاء الاصطناعي التعلم الآلي الشبكة العصبية معالجة الصور تحسين الوضوح والإضاءة والتباين
    ملاحظة هامة يرجى التأكد من صحة البيانات المدخلة قبل إتمام العملية بنجاح تم التحويل بنجاح
    صباح الخير مساء الخير شكرا جزيلا لك بارك الله فيك جزاك الله خيرا مع خالص التحية والتقدير
    الإثنين الثلاثاء الأربعاء الخميس الجمعة السبت الأحد يناير فبراير مارس أبريل مايو يونيو
    يوليو أغسطس سبتمبر أكتوبر نوفمبر ديسمبر ريال يمني ريال سعودي دولار أمريكي درهم دينار جنيه
    ألف مليون مئة عشرة واحد اثنان ثلاثة أربعة خمسة ستة سبعة ثمانية تسعة صفر
    وثيقة رسمية شهادة تخرج عقد عمل كشف حساب إيصال استلام تذكرة سفر حجز فندقي
    بحث رجوع التالي السابق إغلاق فتح حفظ تعديل حذف مشاركة إرسال تحميل تنزيل تسجيل الدخول
    إنشاء حساب كلمة المرور رمز التحقق إشعارات رسائل محادثة اتصال فيديو صورة ملف مستند
    الرئيسية الملف الشخصي القائمة الرئيسية متابعة إعجاب تعليق رد تحويل رصيد سحب إيداع دفع
    بلا نت على نت المعرض الكاميرا العدسة نسخ المحدد تحديد الكل مسح تدوير يسار يمين تكبير
    حالة الطلب رقم العملية المرسل المستلم العمولة الرصيد المتاح البنك الأهلي الكريمي بنك اليمن
    واتساب تيليجرام فيسبوك انستغرام تويتر يوتيوب خرائط جوجل متجر التطبيقات الإعدادات العامة
    """

    english_corpus = """
    Welcome to Smart Image Text Copier offline Arabic and English OCR neural recognition engine
    Total Amount Invoice Number Receipt Date Time Phone Number Email Address Website Link
    Account Balance Transfer Confirmation Reference Code Transaction ID Payment Successful
    Artificial Intelligence Machine Learning Deep Neural Network Image Enhancement Sharpening
    Settings Profile Dashboard Home Search Share Copy Paste Select All Clear Download Upload
    Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June
    July August September October November December Customer Support Order Delivery Tracking
    Username Password Verification Code Security Alert System Update Version Download Ready
    Hello World Thank You Please Confirm Your Details Before Submitting The Form Successfully
    Liquid Glass Interface Smooth Animation Camera Capture Screen Lens Offline Privacy First
    Back Next Cancel Save Edit Delete Done Close Open Continue Submit Confirm Retry Refresh
    Messages Notifications Calls Contacts Gallery Photos Files Documents Calendar Notes Maps
    Sign In Sign Out Log In Register Create Account Forgot Password Help About Privacy Terms
    Status Active Pending Completed Failed Approved Declined Sent Received Paid Unpaid Free
    Cards Button Default Hover Loading Modal Window Table Row Slider Switch Toggle On Off
    Secondary Primary Search Projects Create Workspace Invite Member Upgrade Plan Insights
    Data Insights Recent Activity WiFi Bluetooth Battery Storage Memory Display Sound Network
    """

    def build_top_bigrams(text, alphabet_check, limit=380):
        counts = Counter()
        total = 0
        for word in text.split():
            w = "".join(ch for ch in word.lower() if alphabet_check(ch))
            if len(w) < 2:
                continue
            padded = f"^{w}$"
            for i in range(len(padded) - 1):
                bg = padded[i:i + 2]
                counts[bg] += 1
                total += 1
        top = counts.most_common(limit)
        return {
            bg: round(math.log((cnt + 1.0) / (total + limit)), 4)
            for bg, cnt in top
        }

    ar_bigrams = build_top_bigrams(
        arabic_corpus, lambda c: "\u0600" <= c <= "\u06FF", limit=380
    )
    en_bigrams = build_top_bigrams(
        english_corpus, lambda c: "a" <= c <= "z", limit=320
    )

    ar_repairs = {
        "ا ل": "ال",
        "ل ا": "لا",
        "ل أ": "لأ",
        "ل إ": "لإ",
        "ل آ": "لآ",
        "ب س م": "بسم",
        "ا لله": "الله",
        "ر قم": "رقم",
        "تا ريخ": "تاريخ",
        "المبلغ الاجمالي": "المبلغ الإجمالي",
        "السالم عليكم": "السلام عليكم",
        "الارقام": "الأرقام",
        "الاعدادات": "الإعدادات",
        "الاتصال": "الاتصال",
        "تحو يل": "تحويل",
        "ر صيد": "رصيد",
        "م شاركة": "مشاركة",
        "ت حد يد": "تحديد",
    }
    return ar_bigrams, en_bigrams, ar_repairs


def main():
    print("Training Deep VisionStrategyMLP v3 (10 -> 32 -> 16 -> 6)...")
    vision_all = generate_vision_dataset(n_per_class=750)
    random.shuffle(vision_all)
    split_v = int(len(vision_all) * 0.8)
    v_train, v_val = vision_all[:split_v], vision_all[split_v:]

    vision_mlp = DeepMLP(10, 32, 16, 6)
    vision_mlp.train(v_train, epochs=42, lr=0.035)
    v_acc = vision_mlp.evaluate(v_val)
    print(f"  VisionStrategyMLP v3 validation accuracy: {v_acc * 100:.2f}%")

    print("Training Deep TextQualityMLP v3 (10 -> 24 -> 12 -> 2)...")
    text_all = generate_text_quality_dataset(n_per_class=1600)
    random.shuffle(text_all)
    split_t = int(len(text_all) * 0.8)
    t_train, t_val = text_all[:split_t], text_all[split_t:]

    text_mlp = DeepMLP(10, 24, 12, 2)
    text_mlp.train(t_train, epochs=38, lr=0.032)
    t_acc = text_mlp.evaluate(t_val)
    print(f"  TextQualityMLP v3 validation accuracy: {t_acc * 100:.2f}%")

    print("Training Arabic & English Bigram Language Models...")
    ar_bigrams, en_bigrams, ar_repairs = train_language_models()
    print(
        f"  Exported {len(ar_bigrams)} Arabic bigrams, {len(en_bigrams)} English bigrams, "
        f"{len(ar_repairs)} repair rules."
    )

    model_bundle = {
        "model_name": "Nasikh-Offline-AI-v3",
        "version": 3,
        "vision_classes": [
            "CLEAN_DOCUMENT",
            "DARK_MODE_SCREENSHOT",
            "LOW_LIGHT_CAMERA",
            "BLURRY_SMALL_TEXT",
            "NOISY_PAPER_PHOTO",
            "MIXED_UI_SCREENSHOT",
        ],
        "vision_mlp": vision_mlp.to_dict(),
        "text_quality_mlp": text_mlp.to_dict(),
        "ar_bigrams": ar_bigrams,
        "en_bigrams": en_bigrams,
        "ar_repairs": ar_repairs,
        "validation_metrics": {
            "vision_accuracy": round(v_acc, 4),
            "text_quality_accuracy": round(t_acc, 4),
        },
    }

    out_dir = os.path.join("app", "src", "main", "assets", "ai_model")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "nasikh_offline_ai_v3.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(model_bundle, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Saved trained Nasikh-Offline-AI-v3 to {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
