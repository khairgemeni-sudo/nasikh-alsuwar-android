#!/usr/bin/env python3
"""
Trains the on-device Offline AI Model (Nasikh Offline AI v1) for Android:
1. VisionStrategyMLP (10 -> 24 -> 5): Predicts optimal pre-OCR enhancement strategy
   (Clean Document, Dark Mode Screenshot, Low-Light Camera, Blurry Small Text, Noisy Paper).
2. TextQualityMLP (10 -> 20 -> 2): Distinguishes real Arabic/English/Numeric text lines
   from OCR icon/border noise false positives.
3. Arabic & English Character Bigram Language Model: Scores contextual OCR token repairs.

Exports trained weights to:
  app/src/main/assets/ai_model/nasikh_offline_ai_v1.json
"""

import json
import math
import os
import random
from collections import Counter

random.seed(42)


def relu(x):
    return x if x > 0.0 else 0.0


def softmax(logits):
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


class MLP:
    def __init__(self, in_dim, hidden_dim, out_dim):
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        scale1 = math.sqrt(2.0 / in_dim)
        scale2 = math.sqrt(2.0 / hidden_dim)
        self.w1 = [
            [random.gauss(0.0, scale1) for _ in range(in_dim)]
            for _ in range(hidden_dim)
        ]
        self.b1 = [0.0] * hidden_dim
        self.w2 = [
            [random.gauss(0.0, scale2) for _ in range(hidden_dim)]
            for _ in range(out_dim)
        ]
        self.b2 = [0.0] * out_dim

    def forward(self, x):
        z1 = [
            sum(self.w1[h][i] * x[i] for i in range(self.in_dim)) + self.b1[h]
            for h in range(self.hidden_dim)
        ]
        a1 = [relu(v) for v in z1]
        z2 = [
            sum(self.w2[o][h] * a1[h] for h in range(self.hidden_dim)) + self.b2[o]
            for o in range(self.out_dim)
        ]
        probs = softmax(z2)
        return z1, a1, probs

    def predict(self, x):
        _, _, probs = self.forward(x)
        best = max(range(self.out_dim), key=lambda i: probs[i])
        return best, probs

    def train(self, dataset, epochs=45, lr=0.04, l2=1e-4):
        for epoch in range(epochs):
            random.shuffle(dataset)
            cur_lr = lr * (0.96 ** epoch)
            for x, y in dataset:
                z1, a1, probs = self.forward(x)

                # Output layer gradients (cross-entropy + softmax)
                dz2 = [probs[o] - (1.0 if o == y else 0.0) for o in range(self.out_dim)]

                # Hidden layer gradients
                da1 = [
                    sum(self.w2[o][h] * dz2[o] for o in range(self.out_dim))
                    for h in range(self.hidden_dim)
                ]
                dz1 = [da1[h] if z1[h] > 0.0 else 0.0 for h in range(self.hidden_dim)]

                # Update w2, b2
                for o in range(self.out_dim):
                    self.b2[o] -= cur_lr * dz2[o]
                    for h in range(self.hidden_dim):
                        self.w2[o][h] -= cur_lr * (dz2[o] * a1[h] + l2 * self.w2[o][h])

                # Update w1, b1
                for h in range(self.hidden_dim):
                    self.b1[h] -= cur_lr * dz1[h]
                    for i in range(self.in_dim):
                        self.w1[h][i] -= cur_lr * (dz1[h] * x[i] + l2 * self.w1[h][i])

    def evaluate(self, dataset):
        correct = 0
        for x, y in dataset:
            pred, _ = self.predict(x)
            if pred == y:
                correct += 1
        return correct / max(1, len(dataset))

    def to_dict(self):
        return {
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "out_dim": self.out_dim,
            "w1": [[round(v, 5) for v in row] for row in self.w1],
            "b1": [round(v, 5) for v in self.b1],
            "w2": [[round(v, 5) for v in row] for row in self.w2],
            "b2": [round(v, 5) for v in self.b2],
        }


def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def generate_vision_dataset(n_per_class=500):
    """
    10 features:
      [mean_lum, std_lum, dark_ratio, bright_ratio, p10, p90,
       contrast_span, edge_sharpness, noise_level, size_norm]
    Classes:
      0: CLEAN_DOCUMENT
      1: DARK_MODE_SCREENSHOT
      2: LOW_LIGHT_CAMERA
      3: BLURRY_SMALL_TEXT
      4: NOISY_PAPER_PHOTO
    """
    data = []
    for _ in range(n_per_class):
        # 0: CLEAN_DOCUMENT
        mean_l = clamp(random.gauss(0.84, 0.08), 0.65, 0.98)
        p10 = clamp(random.gauss(0.18, 0.09), 0.02, 0.40)
        p90 = clamp(random.gauss(0.95, 0.04), 0.84, 1.0)
        data.append(([
            mean_l,
            clamp(random.gauss(0.24, 0.05), 0.12, 0.40),
            clamp(random.gauss(0.11, 0.06), 0.02, 0.28),
            clamp(random.gauss(0.80, 0.10), 0.60, 0.96),
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.72, 0.12), 0.45, 0.98),
            clamp(random.gauss(0.12, 0.06), 0.01, 0.28),
            clamp(random.gauss(0.75, 0.16), 0.45, 1.0),
        ], 0))

        # 1: DARK_MODE_SCREENSHOT (white text on dark background)
        mean_l = clamp(random.gauss(0.18, 0.08), 0.03, 0.38)
        p10 = clamp(random.gauss(0.06, 0.04), 0.0, 0.18)
        p90 = clamp(random.gauss(0.70, 0.18), 0.28, 0.98)
        data.append(([
            mean_l,
            clamp(random.gauss(0.22, 0.08), 0.08, 0.42),
            clamp(random.gauss(0.78, 0.11), 0.56, 0.97),
            clamp(random.gauss(0.10, 0.06), 0.01, 0.28),
            p10, p90, clamp(p90 - p10),
            clamp(random.gauss(0.68, 0.15), 0.35, 0.98),
            clamp(random.gauss(0.10, 0.06), 0.01, 0.26),
            clamp(random.gauss(0.72, 0.18), 0.35, 1.0),
        ], 1))

        # 2: LOW_LIGHT_CAMERA (dim gray, compressed dynamic range)
        mean_l = clamp(random.gauss(0.40, 0.09), 0.22, 0.58)
        p10 = clamp(random.gauss(0.20, 0.07), 0.08, 0.38)
        p90 = clamp(random.gauss(0.58, 0.09), 0.40, 0.74)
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

        # 3: BLURRY_SMALL_TEXT (low sharpness or small resolution)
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

        # 4: NOISY_PAPER_PHOTO (speckled / textured paper, high noise)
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


def generate_text_quality_dataset(n_per_class=1200):
    """
    10 features:
      [len_norm, alnum_ratio, arabic_ratio, latin_ratio, digit_ratio,
       symbol_ratio, tess_conf_norm, bigram_score, aspect_ratio_norm, word_count_norm]
    Classes:
      0: NOISE (UI icon / border / speck false positive)
      1: VALID_TEXT (Arabic, English, Mixed, or Numbers)
    """
    data = []
    for _ in range(n_per_class):
        # 0: NOISE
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

        # 1: VALID_TEXT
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
            # Phone numbers, prices, dates, codes (even short!)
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
            # Mixed Arabic + English + Numbers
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


def train_bigram_language_models():
    arabic_corpus = """
    بسم الله الرحمن الرحيم السلام عليكم ورحمة الله وبركاته مرحبا بكم في تطبيق ناسخ الصور الذكي
    استخراج النصوص العربية والإنجليزية والأرقام من الصور والشاشة بدون إنترنت بدقة عالية جدا
    رقم الهاتف العنوان التاريخ الوقت المبلغ الإجمالي الفاتورة الحساب البنكي التحويل المالي
    الجمهورية اليمنية المملكة العربية السعودية الإمارات العربية المتحدة مصر الأردن الكويت قطر عمان البحرين
    الاسم الكامل رقم الهوية الوطنية جواز السفر تاريخ الميلاد تاريخ الانتهاء الجهة المصدرة
    شركة مؤسسة مكتب مركز جامعة كلية مدرسة مستشفى صيدلية مطعم فندق متجر سوق إلكتروني
    الطلب رقم تفاصيل الدفع السعر الإجمالي الضريبة الخصم الشحن التوصيل المجاني
    اللغة العربية والإنجليزية قراءة النصوص بوضوح وسرعة فائقة نسخ ولصق ومشاركة فورية
    إعدادات التطبيق الحفظ التلقائي البحث السريع التحديث الجديد الإصدار الحديث
    الذكاء الاصطناعي التعلم الآلي معالجة الصور تحسين الوضوح والإضاءة والتباين
    ملاحظة هامة يرجى التأكد من صحة البيانات المدخلة قبل إتمام العملية بنجاح
    صباح الخير مساء الخير شكرا جزيلا لك بارك الله فيك جزاك الله خيرا مع التحية
    الإثنين الثلاثاء الأربعاء الخميس الجمعة السبت الأحد يناير فبراير مارس أبريل مايو يونيو يوليو أغسطس سبتمبر أكتوبر نوفمبر ديسمبر
    ريال دولار درهم دينار جنيه ألف مليون مئة عشرة واحد اثنان ثلاثة أربعة خمسة ستة سبعة ثمانية تسعة صفر
    """

    english_corpus = """
    Welcome to Smart Image Text Copier offline Arabic and English OCR recognition engine
    Total Amount Invoice Number Receipt Date Time Phone Number Email Address Website Link
    Account Balance Transfer Confirmation Reference Code Transaction ID Payment Successful
    Artificial Intelligence Machine Learning Deep Neural Network Image Enhancement Sharpening
    Settings Profile Dashboard Home Search Share Copy Paste Select All Clear Download Upload
    Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June
    July August September October November December Customer Support Order Delivery Tracking
    Username Password Verification Code Security Alert System Update Version Download Ready
    Hello World Thank You Please Confirm Your Details Before Submitting The Form Successfully
    """

    def build_top_bigrams(text, alphabet_check, limit=260):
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
        arabic_corpus, lambda c: "\u0600" <= c <= "\u06FF", limit=260
    )
    en_bigrams = build_top_bigrams(
        english_corpus, lambda c: "a" <= c <= "z", limit=260
    )
    return ar_bigrams, en_bigrams


def main():
    print("Training VisionStrategyMLP (10 -> 24 -> 5)...")
    vision_all = generate_vision_dataset(n_per_class=500)
    random.shuffle(vision_all)
    split_v = int(len(vision_all) * 0.8)
    v_train, v_val = vision_all[:split_v], vision_all[split_v:]

    vision_mlp = MLP(10, 24, 5)
    vision_mlp.train(v_train, epochs=45, lr=0.04)
    v_acc = vision_mlp.evaluate(v_val)
    print(f"  VisionStrategyMLP validation accuracy: {v_acc * 100:.2f}%")

    print("Training TextQualityMLP (10 -> 20 -> 2)...")
    text_all = generate_text_quality_dataset(n_per_class=1200)
    random.shuffle(text_all)
    split_t = int(len(text_all) * 0.8)
    t_train, t_val = text_all[:split_t], text_all[split_t:]

    text_mlp = MLP(10, 20, 2)
    text_mlp.train(t_train, epochs=40, lr=0.035)
    t_acc = text_mlp.evaluate(t_val)
    print(f"  TextQualityMLP validation accuracy: {t_acc * 100:.2f}%")

    print("Training Arabic & English Bigram Language Models...")
    ar_bigrams, en_bigrams = train_bigram_language_models()
    print(f"  Exported {len(ar_bigrams)} Arabic bigrams and {len(en_bigrams)} English bigrams.")

    model_bundle = {
        "model_name": "Nasikh-Offline-AI-v1",
        "version": 1,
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
        "validation_metrics": {
            "vision_accuracy": round(v_acc, 4),
            "text_quality_accuracy": round(t_acc, 4),
        },
    }

    out_dir = os.path.join("app", "src", "main", "assets", "ai_model")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "nasikh_offline_ai_v1.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(model_bundle, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Saved trained on-device AI model to {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
