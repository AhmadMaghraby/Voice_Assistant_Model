# Model 2: ASR (Whisper)

كل الأوامر من فولدر المشروع الرئيسي `Voice_Assistant_Model`.

## التسطيب

```powershell
.venv\Scripts\activate
pip install -r model2_asr\requirements.txt
```

جهاز جديد: اعمل الأول `python -m venv .venv`.

## الاختبارات (من غير تنزيل المودل)

```powershell
python -m pytest model1_vad model2_asr
```

## تجربة على ملف صوت

```powershell
python -m model2_asr.test_asr "C:\real\file.ogg" --limit 3
```

- أول تشغيل بينزّل المودل من Hugging Face (حوالي 1.6 جيجا) ومحتاج نت. بعدها بيشتغل من الجهاز.
- شيل `--limit 3` عشان يفرّغ الملف كله.
- النتيجة في `outputs/asr/` (ملف `.txt` يتفتح في VS Code، وملف `.json`).
- `--beam 1` أسرع غالبًا (الافتراضي 5)، قارن الدقة.
- `--language`: الافتراضي `auto` (يختار عربي أو إنجليزي لكل جملة)، أو `ar` / `en`. `auto` فيه خطوة زيادة، فأبطأ.
- `aliases.txt`: بعد Whisper، الكتابة العربي المعروفة للمصطلح بتتحول للإنجليزي (`الساكشن` -> `الـ suction`). تطابق بالظبط بس، والنص الأصلي محفوظ في `raw_text`. `--no-aliases` يقفلها.
- `--terms` يبعت `terms.txt` كـ hint (مقفول افتراضيًا).
- `[uncertain]`: ثقة الجملة أقل من 0.6، وما يتبنيش عليها تصرف من غير تأكيد.

## المودل بعد الـ fine-tuning

```python
WhisperAsr(AsrConfig(model_path="outputs/converted"))
```

`model_path` فولدر ناتج من `finetuning/export_ctranslate2.py`. لو ناقصه ملف بيقف برسالة واضحة، وما بينزّلش حاجة. من غيره بيستخدم `large-v3-turbo` زي الأول.

## التقييم (validation)

1. سجّل كل أمر من `commands.txt` في ملف لوحده، وسمّيه برقمه: `01.ogg`, `02.m4a` ... (بيقرا wav / ogg / mp3 / m4a).
2. حط الملفات في `data/commands/` (مش بيترفع على GitHub).
3. شغّل:

```powershell
python -m model2_asr.evaluate
python -m model2_asr.evaluate --terms
python -m model2_asr.evaluate --language ar
```

بيطبع كل أمر (اتقال إيه واتسمع إيه)، وبعدين: نسبة غلط الكلمات (WER)، الأوامر الصح بالكامل، المصطلحات الإنجليزي، والأهم **الغلط اللي ما اتعلّمش عليه `uncertain`**. النتيجة بتتحفظ في `outputs/eval/`.

أنواع الأوامر: `mixed` (01-20)، `msa` فصحى (21-28)، `english` (29-36). التقرير بيطلّع أرقام كل نوع لوحده.

المصطلح المكتوب بحروف عربي (مثلًا "كلامب") بيتحسب غلط، لأن المطلوب الإنجليزي بحروف إنجليزي.

## الملفات

| ملف | وظيفته |
|---|---|
| `whisper_asr.py` | `SpeechSegment` -> `Transcript` |
| `terms.txt` | مصطلحات تتبعت كـ hint مع `--terms` |
| `test_asr.py` | VAD ثم ASR على ملف |
| `aliases.txt` / `aliases.py` | تحويل نطق المصطلحات العربي للإنجليزي |
| `commands.txt` | أوامر التقييم ونصها الصح |
| `evaluate.py` | حساب نسبة الغلط |
| `tests/` | اختبارات من غير المودل |
