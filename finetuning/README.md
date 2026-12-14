# Fine-tuning

## الترتيب

1. [تسجيل](#التسجيل)
2. [دمج](#دمج-تسجيلات-شخص-تاني) لو حد تاني سجّل
3. [تقسيم](#تقسيم-الداتا)
4. [ضغط ورفع على Kaggle](#الضغط-والرفع-على-kaggle)
5. [تدريب وتقييم وتحويل](#التدريب-والتقييم-والتحويل) في الـ notebook
6. [توصيل المودل بالمشروع](#توصيل-المودل-بالمشروع)

كل الأوامر من فولدر المشروع الرئيسي `Voice_Assistant_Model`.

## التسطيب

```powershell
.venv\Scripts\activate
pip install -r finetuning\requirements.txt
```

## التسجيل

```powershell
python -m finetuning.record --speaker spk01 --limit 5
```

- كل شخص له اسم ثابت: `spk01`, `spk02` ... (من غير اسمه الحقيقي).
- `Space` يبدأ ويوقف، `Enter` يحفظ، `P` يسمعك، `S` يتخطى. `Space` تاني قبل الحفظ يعيد.
- حرفين `P` و`S` محتاجين الكيبورد إنجليزي، أو استخدم الأزرار.
- استنى لحظة بعد `Space` قبل الكلام. بعد ما توقف، التسجيل بيكمل نص ثانية لوحده عشان آخر كلمة ما تتقطعش.
- من غير `--limit` يعرض كل الأوامر اللي المتكلم ده لسه ما سجلهاش، فينفع التسجيل على مرات.
- متكلمين `train` و`val` بيقروا `prompts.txt`، ومتكلم `test` بيقرا `test_prompts.txt`. الأداة بتختار لوحدها من `speakers.txt`.

الناتج في `data/finetune/` (مش بيترفع على GitHub):

```
audio/spk01_0001.wav     16kHz mono
metadata.csv             file, speaker, type, text
```

## دمج تسجيلات شخص تاني

الشخص التاني يبعت فولدر `data/finetune` بتاعه مضغوط (مش على GitHub). فك الضغط، وبعدين:

```powershell
python -m finetuning.merge spk02\data\finetune
```

بينسخ تسجيلاته ويضيف سطورها على `metadata.csv`، ومن غير ما يمسح حاجة. لو فيه تعارض بيقف وما يغيرش حاجة.

## تقسيم الداتا

```powershell
python -m finetuning.split
```

| المجموعة | بنستخدمها في إيه |
|---|---|
| train | الموديل بيتعلم منها |
| val | متابعة التدريب ومعرفة نوقف إمتى |
| test | الامتحان الأخير |

- التقسيم بالشخص (`speakers.txt`): كل شخص في مجموعة واحدة بس.
- جمل `test_prompts.txt` ما تدخلش `train` ولا `val`.
- الناتج في `data/finetune/splits/`. شغّله تاني بعد أي تسجيل جديد.
- التحذير `WARNING` معناه إن المجموعة لسه ناقصها نوع.

## الضغط والرفع على Kaggle

```powershell
New-Item -ItemType Directory -Force outputs
```

```powershell
tar -a -c -f outputs\kaggle_data.zip -C data\finetune audio splits
```

```powershell
tar -a -c -f outputs\kaggle_code.zip --exclude __pycache__ finetuning model2_asr model3_intent shared
```

1. على Kaggle: Create > New Dataset، وارفع الملفين. **لازم Private** (دي أصوات ناس).
2. Create > New Notebook > File > Import Notebook، واختار `finetuning/kaggle_train.ipynb`.
3. Add Input واختار الـ dataset، وفي Settings: Accelerator = GPU، وInternet = On.

## التدريب والتقييم والتحويل

شغّل خلايا الـ notebook بالترتيب. التسطيب (مكتوب في أول خلية):

```
pip install "transformers==4.57.1" "peft==0.17.1" "accelerate==1.10.1" "ctranslate2==4.9.1" "faster-whisper==1.2.1" soundfile soxr
```

| الخطوة | الأمر | الناتج |
|---|---|---|
| تدريب | `python -m finetuning.train_lora` | `outputs/lora/adapter` |
| تقييم | `python -m finetuning.evaluate_wer --adapter outputs/lora/adapter` | جدول WER و CER و critical WER، و`outputs/wer/*.csv` |
| تحويل | `python -m finetuning.export_ctranslate2 --adapter outputs/lora/adapter` | `outputs/converted` (int8) |
| تقييم المحوّل | `python -m finetuning.evaluate_wer --skip-base --converted outputs/converted` | نفس الجدول للمودل اللي هيشتغل فعلًا |

- التدريب بيقف لو متكلم في مجموعتين، أو جملة test في train أو val، وبيوقف لوحده لما الـ val ما يتحسنش.
- **critical WER**: الغلط في أسماء الأدوات والأرقام والنفي بس. ده أهم من الـ WER العادي.
- الجمل المخلوطة بتتعلم على إنها عربي، لأن `auto` كان بيحسبها إنجليزي.
- الكود ده لسه ما اتشغلش على GPU. لو خلية وقفت، الأغلب السبب نسخة مكتبة.

## توصيل المودل بالمشروع

1. نزّل `converted_model.zip` من Output وفكّه:

```powershell
Expand-Archive converted_model.zip outputs\converted
```

2. جرّبه:

```powershell
python -m shared.assistant_pipeline --wav recording.wav --model-path outputs\converted
```

في الكود: `AsrConfig(model_path="outputs/converted")`.

## قواعد الكتابة

1. العربي بحروف عربي، والإنجليزي بحروف إنجليزي.
2. "الـ" قبل الإنجليزي: `الـ clamp`.
3. المصري يتكتب زي ما اتقال.
4. من غير تشكيل ولا ترقيم.

اقرا الجملة **زي ما هي مكتوبة**. لو قلتها غير كده، عيد.

## ملاحظات

- التسجيل بموافقة صاحبه، ومن غير أي بيانات مرضى.
- متكلمين للاختبار (`test`) ما يدخلوش التدريب خالص.
- جزء من أوامر `prompts.txt` هو نفسه أوامر التقييم في `model2_asr`، فنتيجة الأوامر دي بعد التدريب هتبان أحسن من الحقيقة. الامتحان الحقيقي هو مجموعة `test`.
