# Model 1: VAD (Silero)

كل الأوامر من فولدر المشروع الرئيسي `Voice_Assistant_Model` (مش من جوه `model1_vad`).

## التسطيب (VS Code terminal، Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r model1_vad\requirements.txt
```

## الاختبارات

```powershell
python -m pytest model1_vad
```

## تجربة على ملف صوت

```powershell
python -m model1_vad.test_vad "C:\path\to\audio.wav"
```

بيطبع بداية ونهاية كل جملة، ويحفظها في `outputs/vad/`. بيقرا wav / flac / ogg / mp3.

## الملفات

| ملف | وظيفته |
|---|---|
| `silero.py` | تحميل المودل وإرجاع احتمال الكلام |
| `segmenter.py` | تحويل الاحتمالات لجمل (`SpeechSegment`)، على ملف كامل أو حتة حتة (`push`) من المايك |
| `test_vad.py` | تجربة على ملف |
| `tests/` | اختبارات منطق التقطيع |
