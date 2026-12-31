#!/usr/bin/env python3
"""
Trains the upgraded On-Device Offline AI Model (Nasikh-Offline-AI-v2) for Android:
1. VisionStrategyMLP (10 -> 32 -> 16 -> 5): Deep 2-hidden-layer neural classifier
   predicting the optimal pre-OCR image enhancement pipeline:
   (Clean Document, Dark Mode Screenshot, Low-Light Camera, Blurry Small Text, Noisy Paper).
2. TextQualityMLP (10 -> 24 -> 12 -> 2): Deep 2-hidden-layer neural classifier
   filtering UI icon / border / speck OCR false positives.
3. Expanded Arabic & English Bigram Language Model + Contextual OCR Correction Map.

Exports trained weights directly to:
  app/src/main/assets/ai_model/nasikh_offline_ai_v2.json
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

    def train(self, dataset, epochs=38, lr=0.035, l2=1e-4):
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


def generate_vision_dataset(n_per_class=700):
    data = []
    for _ in range(n_per_class):
        # 0: CLEAN_DOCUMENT
        mean_l = clamp(random.gauss(0.84, 0.08), 0.64, 0.98)
        p10 = clamp(random.gauss(0.18, 0.09), 0.02, 0.40)
        p90 = clamp(random.gauss(0.95, 0.04), 0.84, 1.0)
        data.append(([
            mean_l,
            clamp(random.gauss(0.24, 0.05), 0.12, 0.40),
            clamp(random.gauss(0.11, 0.06), 0.02, 0.28),
            clamp(random.gauss(0.80, 0.10), 0.58, 0.97),
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.72, 0.12), 0.44, 0.98),
            clamp(random.gauss(0.12, 0.06), 0.01, 0.28),
            clamp(random.gauss(0.76, 0.16), 0.44, 1.0),
        ], 0))

        # 1: DARK_MODE_SCREENSHOT
        mean_l = clamp(random.gauss(0.18, 0.08), 0.02, 0.39)
        p10 = clamp(random.gauss(0.06, 0.04), 0.0, 0.18)
        p90 = clamp(random.gauss(0.70, 0.18), 0.26, 0.98)
        data.append(([
            mean_l,
            clamp(random.gauss(0.22, 0.08), 0.08, 0.42),
            clamp(random.gauss(0.78, 0.11), 0.55, 0.98),
            clamp(random.gauss(0.10, 0.06), 0.01, 0.28),
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.68, 0.15), 0.34, 0.98),
            clamp(random.gauss(0.10, 0.06), 0.01, 0.26),
            clamp(random.gauss(0.72, 0.18), 0.34, 1.0),
        ], 1))

        # 2: LOW_LIGHT_CAMERA
        mean_l = clamp(random.gauss(0.40, 0.09), 0.21, 0.58)
        p10 = clamp(random.gauss(0.20, 0.07), 0.07, 0.38)
        p90 = clamp(random.gauss(0.58, 0.09), 0.39, 0.74)
        data.append(([
            mean_l,
            clamp(random.gauss(0.11, 0.04), 0.04, 0.22),
            clamp(random.gauss(0.32, 0.12), 0.10, 0.55),
            clamp(random.gauss(0.08, 0.06), 0.0, 0.25),
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.38, 0.12), 0.15, 0.65),
            clamp(random.gauss(0.36, 0.10), 0.18, 0.60),
            clamp(random.gauss(0.68, 0.18), 0.35, 1.0),
        ], 2))

        # 3: BLURRY_SMALL_TEXT
        mean_l = clamp(random.gauss(0.68, 0.14), 0.42, 0.92)
        p10 = clamp(random.gauss(0.32, 0.10), 0.15, 0.55)
        p90 = clamp(random.gauss(0.84, 0.09), 0.65, 0.96)
        data.append(([
            mean_l,
            clamp(random.gauss(0.15, 0.05), 0.06, 0.28),
            clamp(random.gauss(0.14, 0.08), 0.02, 0.35),
            clamp(random.gauss(0.55, 0.16), 0.25, 0.85),
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.18, 0.08), 0.03, 0.34),
            clamp(random.gauss(0.18, 0.08), 0.04, 0.36),
            clamp(random.gauss(0.28, 0.13), 0.08, 0.52),
        ], 3))

        # 4: NOISY_PAPER_PHOTO
        mean_l = clamp(random.gauss(0.66, 0.12), 0.44, 0.88)
        p10 = clamp(random.gauss(0.22, 0.09), 0.06, 0.42)
        p90 = clamp(random.gauss(0.86, 0.08), 0.68, 0.97)
        data.append(([
            mean_l,
            clamp(random.gauss(0.21, 0.06), 0.10, 0.36),
            clamp(random.gauss(0.18, 0.09), 0.05, 0.40),
            clamp(random.gauss(0.50, 0.15), 0.20, 0.82),
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.56, 0.14), 0.32, 0.86),
            clamp(random.gauss(0.68, 0.13), 0.45, 0.96),
            clamp(random.gauss(0.72, 0.16), 0.40, 1.0),
        ], 4))

    return data


def generate_text_quality_dataset(n_per_class=1400):
    data = []
    for _ in range(n_per_class):
        noise_type = random.choice(["icon", "symbols", "low_conf_junk"])
        if noise_type == "icon":
            data.append(([
                clamp(random.gauss(0.05, 0.03), 0.01, 0.12),
                clamp(random.gauss(0.35, 0.20), 0.0, 0.70),
                clamp(random.gauss(0.05, 0.06), 0.0, 0.20),
                clamp(random.gauss(0.25, 0.18), 0.0, 0.60),
                clamp(random.gauss(0.05, 0.06), 0.0, 0.20),
                clamp(random.gauss(0.62, 0.20), 0.25, 1.0),
                clamp(random.gauss(0.24, 0.13), 0.0, 0.48),
                clamp(random.gauss(0.14, 0.10), 0.0, 0.35),
                clamp(random.gauss(0.12, 0.07), 0.03, 0.30),
                clamp(random.gauss(0.08, 0.04), 0.05, 0.20),
            ], 0))
        elif noise_type == "symbols":
            data.append(([
                clamp(random.gauss(0.12, 0.08), 0.02, 0.35),
                clamp(random.gauss(0.15, 0.10), 0.0, 0.35),
                0.0,
                clamp(random.gauss(0.10, 0.08), 0.0, 0.25),
                clamp(random.gauss(0.05, 0.05), 0.0, 0.15),
                clamp(random.gauss(0.84, 0.10), 0.62, 1.0),
                clamp(random.gauss(0.30, 0.16), 0.0, 0.62),
                clamp(random.gauss(0.08, 0.07), 0.0, 0.25),
                clamp(random.gauss(0.40, 0.25), 0.05, 0.95),
                clamp(random.gauss(0.10, 0.06), 0.05, 0.25),
            ], 0))
        else:
            data.append(([
                clamp(random.gauss(0.10, 0.06), 0.02, 0.25),
                clamp(random.gauss(0.48, 0.16), 0.15, 0.75),
                clamp(random.gauss(0.15, 0.12), 0.0, 0.40),
                clamp(random.gauss(0.28, 0.15), 0.0, 0.55),
                clamp(random.gauss(0.05, 0.06), 0.0, 0.20),
                clamp(random.gauss(0.48, 0.15), 0.25, 0.80),
                clamp(random.gauss(0.16, 0.09), 0.0, 0.32),
                clamp(random.gauss(0.16, 0.09), 0.0, 0.32),
                clamp(random.gauss(0.20, 0.12), 0.05, 0.50),
                clamp(random.gauss(0.10, 0.05), 0.05, 0.25),
            ], 0))

        text_type = random.choice(["arabic", "english", "numbers", "mixed"])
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
                clamp(random.gauss(0.22, 0.14), 0.05, 0.65),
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
    """

    def build_top_bigrams(text, alphabet_check, limit=320):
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
        arabic_corpus, lambda c: "\u0600" <= c <= "\u06FF", limit=320
    )
    en_bigrams = build_top_bigrams(
        english_corpus, lambda c: "a" <= c <= "z", limit=320
    )

    # Common Arabic OCR token repair dictionary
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
    }
    return ar_bigrams, en_bigrams, ar_repairs


def main():
    print("Training Deep VisionStrategyMLP (10 -> 32 -> 16 -> 5)...")
    vision_all = generate_vision_dataset(n_per_class=700)
    random.shuffle(vision_all)
    split_v = int(len(vision_all) * 0.8)
    v_train, v_val = vision_all[:split_v], vision_all[split_v:]

    vision_mlp = DeepMLP(10, 32, 16, 5)
    vision_mlp.train(v_train, epochs=38, lr=0.035)
    v_acc = vision_mlp.evaluate(v_val)
    print(f"  VisionStrategyMLP v2 validation accuracy: {v_acc * 100:.2f}%")

    print("Training Deep TextQualityMLP (10 -> 24 -> 12 -> 2)...")
    text_all = generate_text_quality_dataset(n_per_class=1400)
    random.shuffle(text_all)
    split_t = int(len(text_all) * 0.8)
    t_train, t_val = text_all[:split_t], text_all[split_t:]

    text_mlp = DeepMLP(10, 24, 12, 2)
    text_mlp.train(t_train, epochs=35, lr=0.032)
    t_acc = text_mlp.evaluate(t_val)
    print(f"  TextQualityMLP v2 validation accuracy: {t_acc * 100:.2f}%")

    print("Training Arabic & English Bigram Language Models...")
    ar_bigrams, en_bigrams, ar_repairs = train_language_models()
    print(f"  Exported {len(ar_bigrams)} Arabic bigrams, {len(en_bigrams)} English bigrams, {len(ar_repairs)} repair rules.")

    model_bundle = {
        "model_name": "Nasikh-Offline-AI-v2",
        "version": 2,
        "vision_classes": [
            "CLEAN_DOCUMENT",
            "DARK_MODE_SCREENSHOT",
            "LOW_LIGHT_CAMERA",
            "BLURRY_SMALL_TEXT",
            "NOISY_PAPER_PHOTO",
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
    out_path = os.path.join(out_dir, "nasikh_offline_ai_v2.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(model_bundle, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Saved trained Nasikh-Offline-AI-v2 to {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
