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

- المودل الافتراضي محلي (شوف تحت). لو مش موجود، بيطلع تحذير وبيستخدم `large-v3-turbo`، وده أول مرة بينزل من Hugging Face (حوالي 1.6 جيجا).
- شيل `--limit 3` عشان يفرّغ الملف كله.
- النتيجة في `outputs/asr/` (ملف `.txt` يتفتح في VS Code، وملف `.json`).
- `--beam 1` أسرع غالبًا (الافتراضي 5)، قارن الدقة.
- `--language`: الافتراضي `auto` (يختار عربي أو إنجليزي لكل جملة)، أو `ar` / `en`. سيبها `auto`: `ar` خلّى WER الإنجليزي بين 58% و75%.
- `aliases.txt`: بعد Whisper، الكتابة العربي المعروفة للمصطلح بتتحول للإنجليزي (`الساكشن` -> `الـ suction`). تطابق بالظبط بس، والنص الأصلي محفوظ في `raw_text`. `--no-aliases` يقفلها.
- `--terms` يبعت `terms.txt` كـ hint (مقفول افتراضيًا).
- `[uncertain]`: ثقة الجملة أقل من 0.6، وما يتبنيش عليها تصرف من غير تأكيد.

## المودل الافتراضي

الافتراضي المودل المصري `egyptian-turbo`، من 2026-12-23. على كلام مصري مخلوط بإنجليزي من داتا عامة هو أحسن بكتير من `large-v3-turbo` (WER 27% مقابل 53%). على تسجيلاتنا عرف 4/14 من أسماء الأدوات مقابل 5/14، والفرق كلمة واحدة على عينة صغيرة.

**الرجوع لـ Whisper الأصلي:** `--model large-v3-turbo`، أو `AsrConfig(model="large-v3-turbo")`. ولو عايزه افتراضي على طول، خلّي `AsrConfig.model = BASE_MODEL` في `whisper_asr.py`.

**اللغة:** `auto` بيختار بين عربي وإنجليزي بس، مرة واحدة لكل جملة. Whisper ما يقدرش يختار لغة تالتة.

`egyptian-turbo` هو `mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching` (رخصة MIT) بعد تحويله لـ int8، في `outputs/models/egyptian-turbo-int8` (حوالي 820 ميجا).

الفولدر ده مش بيترفع على GitHub. على جهاز تاني، انسخه لنفس المكان، أو اعمله من جديد بالخطوات دي. التحويل محتاج `transformers`، فاعمله في venv لوحده:

```powershell
pip install "transformers==5.27.1" "ctranslate2==4.9.1" torch
```

```powershell
ct2-transformers-converter --model mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching --output_dir outputs\models\egyptian-turbo-int8 --quantization int8 --copy_files tokenizer.json
```

وبعدين انسخ `preprocessor_config.json` من `openai/whisper-large-v3-turbo` جوه الفولدر.

**السرعة:** Whisper بيكمّل أي جملة لـ 30 ثانية، وده بياخد حوالي 35 ثانية على الجهاز ده. وضع `auto` كان بيعمل ده مرتين، و`one_pass.py` خلّاه مرة واحدة (حوالي 72 -> 37 ثانية للأمر). تقصير الـ 30 ثانية أسرع، بس بيبوّظ الأوامر القصيرة، فما استخدمناهوش.

## المودل بعد الـ fine-tuning

```python
WhisperAsr(AsrConfig(model_path="outputs/converted"))
```

`model_path` فولدر ناتج من `finetuning/export_ctranslate2.py`. لو ناقصه ملف بيقف برسالة واضحة، وما بينزّلش حاجة. من غيره بيستخدم المودل الافتراضي.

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
| `one_pass.py` | تحديد اللغة والتفريغ من نفس قراية الصوت |
| `terms.txt` | مصطلحات تتبعت كـ hint مع `--terms` |
| `test_asr.py` | VAD ثم ASR على ملف |
| `aliases.txt` / `aliases.py` | تحويل نطق المصطلحات العربي للإنجليزي |
| `commands.txt` | أوامر التقييم ونصها الصح |
| `evaluate.py` | حساب نسبة الغلط |
| `tests/` | اختبارات من غير المودل |
