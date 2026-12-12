# Module 4: Assistant

كل الأوامر من فولدر المشروع الرئيسي `Voice_Assistant_Model`.

Module 4 بياخد `IntentResult` (من Model 3) و`PerceptionEvent`، ويقرر ويرد وينفذ. الخرج `Reply` (`shared/contracts.py`).

## القواعد

- **حاجات داخلية بس بتتنفذ**: كل حاجة متخزنة جوه البرنامج (`SessionState`)، ومتسجلة في log بالوقت.
- **الأجهزة (external) ما بتتنفذش**: تشغيل/إيقاف الـ suction وسؤال العلامات الحيوية. بيرد إنه فهم بس مفيش جهاز متوصل (`status = "not_connected"`).
- **نفي أو مش متأكد = ما بينفذش**: بيسأل سؤال قصير فيه الأداة أو الخطوة اللي فهمها. "أيوه/تمام/yes" بعدها ينفذ، و"لأ/no" يلغي.
  - الأمر المنفي عمره ما بيتنفذ، حتى بعد "أيوه".
  - السؤال بيستنى 30 ثانية بس. أي أمر جديد بيلغيه.
  - "أيوه" من غير سؤال: سكوت.
  - لو الأداة مش مفهومة: بيطلب يتقال تاني، من غير سؤال مستني.
- **`other` = سكوت**: من غير رد ولا تسجيل. المساعد ما يتكلمش لو محدش كلمه.
- **لغة الرد** نفس `detected_language` (عربي -> مصري، إنجليزي -> إنجليزي). لو مش موجودة، من الحروف المكتوبة.

| النية | بيعمل إيه |
|---|---|
| `request_tool` | يسجل الطلب ويزوّد عداد الأداة |
| `ask_tool_location` | يسجل السؤال، ويقول إنه مش عارف المكان |
| `report_step` | يعلّم الخطوة خلصت ويسجل الوقت. لو مش لاقيها في القايمة أو ليها أكتر من معنى: ما يسجلش حاجة |
| `ask_step` | الخطوة الحالية واللي بعدها |
| `ask_missing` | الخطوات اللي فاتت (قبل آخر خطوة اتسجلت)، والتفكيرات |
| `count_items` | العدد اللي اتقال قبل كده، أو عدد الطلبات المتسجلة. لو مفيش: يقول مفيش، من غير تخمين |
| `dismiss_alert` | يقفل التنبيه لو فيه |
| `repeat_last` | يعيد آخر رد |
| `set_reminder` | يسجل التفكير (مفيش منبه بالوقت لسه، بيظهر مع `ask_missing`) |
| `close_checklist` | لو فيه خطوات ما اتسجلتش: ينبّه ويسأل الأول |
| `equipment_action`، `ask_vital` | external: ما بيتنفذش، `not_connected` |

## الملفات

| ملف | وظيفته |
|---|---|
| `assistant.py` | `Assistant.handle(intent, event) -> Reply`، و`is_addressed(event)` |
| `state.py` | `SessionState`: الـ log، الخطوات، العدادات، التنبيه، آخر رد، السؤال المستني |
| `steps.txt` | **مثال placeholder للخطوات، مش محتوى طبي. التيم لازم يبدّله** |
| `replies.txt` | كل الردود بالمصري والإنجليزي |
| `devices.py` | مكان توصيل الأجهزة بعدين (`NoDevices` دلوقتي) |
| `tests/` | اختبارات من غير مودل ولا مايك |

## تغيّر رد

عدّل السطر في `replies.txt`: `المفتاح | مصري | إنجليزي`. سيب اللي بين `{}` زي ما هو.

## تغيّر الخطوات

`steps.txt`: سطر لكل خطوة بالترتيب: `id | الاسم بالعربي | الاسم بالإنجليزي | كلمات بتشاور عليها`.

## توصيل جهاز بعدين

اعمل class فيها `execute(action) -> "done"` أو `"not_connected"`، وابعتها: `Assistant(devices=...)`. Model 3 مش هيتغير.

## النداء باسم المساعد

لسه تحت المراجعة. لما يتقرر، يتضاف في `is_addressed(event)` في `assistant.py` بس (فيها TODO). دلوقتي كل جملة بتتحسب موجهة للمساعد.

## مع الـ pipeline

```python
from shared.assistant_pipeline import AssistantPipeline
from shared.pipeline import create_default_pipeline

pipeline = create_default_pipeline()
turns = AssistantPipeline().process_audio(pipeline, audio)
```

## تجربة بالكتابة

```powershell
python test_assistant_text.py
```

اكتب جملة وشوف `IntentResult` و`Reply`. ابدأ السطر بـ `?` عشان يتعامل كأنه `uncertain`.

## الاختبارات

```powershell
python -m pytest module4_assistant
```
