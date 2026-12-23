# Model 3: Intent (قواعد)

كل الأوامر من فولدر المشروع الرئيسي `Voice_Assistant_Model`.

Model 3 بيفهم الجملة بس، ما بينفذش حاجة. الدخل `PerceptionEvent` والخرج `IntentResult` (`shared/contracts.py`).
مفيش مودل ولا LLM: قواعد في ملفات نص. القاعدة: **أمر غلط أخطر من أمر ما اتفهمش**، فلو مش متأكد بيطلب تأكيد.

## بيشتغل إزاي

1. الجملة بتتوحد (`normalize.py`): قاموس `model2_asr/aliases.txt` الأول (`الساكشن` -> `suction`)، وبعدين شيل التشكيل والتطويل، أ/إ/آ -> ا، ة -> ه، ى -> ي، الإنجليزي حروف صغيرة، وشيل الترقيم و"الـ" والـ the / a / an.
2. النفي بيتعلّم (`negation.txt`): `متشيلش`، `ما تشيلش`، `لا تقطع`، `مش عايز`، `بلاش`، `don't`، `do not`، `never`. "ولا لأ" و"ولا مش" سؤال، مش نفي.
3. الأدوات بتتعرف من `tools.txt`، وكل كتابة بتتحول لاسم واحد (`المشرط` -> `scalpel`).
4. كل قاعدة في `patterns.txt` بتتجرب، وأحسن ماتش بيكسب.

`needs_confirmation = True` لو: الـ ASR قال `uncertain`، أو نيتين اتطابقوا بنفس القوة، أو النية محتاجة أداة وما لقيناش أداة معروفة، أو أكتر من أداة في الجملة، أو فيه نفي، أو الماتش ناقص، أو فيه كلمة فرقها حرف واحد عن علامة نفي أو اسم أداة ("nefer"، "clamb")، أو طلب تشغيل/إيقاف أداة مش في `@powered`، أو فيه كلمة شك من `@doubt`. السبب دايمًا في `reasons`.
لو مفيش قاعدة اتطابقت: `intent = "other"` ومن غير تأكيد (المساعد يسكت).

النوايا: `request_tool`، `ask_tool_location`، `equipment_action`، `ask_step`، `report_step`، `ask_missing`، `count_items`، `dismiss_alert`، `repeat_last`، `set_reminder`، `ask_vital`، `close_checklist`، `end_session`، `other`، و`unclear` (أداة معروفة بس الطلب مش مفهوم، فبيسأل)، وكمان `confirm` و`cancel` (ردود "أيوه" / "لأ" على سؤال تأكيد).

## الملفات

| ملف | وظيفته |
|---|---|
| `patterns.txt` | قواعد النية، وطريقة الكتابة مشروحة في أوله |
| `tools.txt` | الأدوات وكتاباتها |
| `negation.txt` | علامات النفي |
| `normalize.py` | توحيد الكتابة |
| `rules.py` | قراية الملفات والمطابقة |
| `classifier.py` | `classify(event) -> IntentResult` |
| `examples.txt` | جمل متعلّمة للتقييم: `النص \| النية \| الأداة \| منفي` |
| `heldout.txt` | امتحان مقفول (held-out v2). لو جملة غلطت، صلّح القاعدة مش الجملة |
| `dev_v2.txt` | جمل متنوعة (مصري، فصحى، إنجليزي، مخلوط) للشغل على القواعد |
| `heldout_v3.txt` | امتحان مقفول اتفصل قبل تعديل القواعد. فيه اختبار بيقفل محتواه |
| `unrelated.txt` | 300 جملة مالهاش علاقة بالعمليات (MASSIVE، رخصة CC BY 4.0)، لقياس الأوامر الوهمية |
| `evaluate.py` | حساب الدقة على كل المجموعات |
| `robustness.py` | نفس الجمل بعد دوشة زي غلط الـ ASR |
| `eval_transcripts.py` | الدقة على نص Whisper الحقيقي من CSV |
| `tests/` | اختبارات من غير مودل ولا نت |

## تضيف جملة جديدة

1. افتح `patterns.txt` وزوّد سطر تحت النية: `request_tool | هات/ناولني * {tool}`.
   - `أ/ب` واحدة من دول، `[كلمة]` اختيارية، `*` لحد 3 كلمات أي حاجة، `{tool}` أداة، `{tool!}` أداة معروفة بس (لو مش معروفة القاعدة ما تتطابقش)، `{step}` اسم خطوة، `{text}` نص حر، `^` و`$` أول وآخر الجملة.
   - اكتب من غير تشكيل ولا ترقيم. أ/ة/ى بتتوحد لوحدها.
   - لو القاعدة واسعة وممكن تغلط، حط ثقة أقل من 1.0 في العمود التالت، فتطلب تأكيد.
2. زوّد الجملة في `examples.txt` بالنية الصح. ما تحطش فيه جملة من `heldout.txt` أو `heldout_v3.txt`، فيه اختبار بيمنع ده.
3. شغّل التقييم والدوشة والاختبارات.

## تضيف أداة

سطر في `tools.txt`: `needle = needle, needles, إبرة`. كل كتابة لازم تشاور على أداة واحدة، وإلا الملف بيرفض يتقري.
لو الكتابة نطق عربي لكلمة إنجليزي (زي `نيدل`)، الأحسن تتحط في `model2_asr/aliases.txt`.

## التقييم

```powershell
python -m model3_intent.evaluate
```

بيطبع الدقة لكل نية، وكل غلطة بالقاعدة اللي اتطابقت والسبب.
الجملة صح لو النية والأداة والنفي التلاتة صح.

| المجموعة | منين |
|---|---|
| development | `examples.txt` (القواعد اتكتبت عليها) |
| held-out v1 | `finetuning/test_prompts.txt`، والإجابات في `examples.txt` |
| held-out v2 | `heldout.txt` |
| development v2 | `dev_v2.txt` |
| held-out v3 | `heldout_v3.txt` (مقفول، وبيطبع الأرقام لكل لغة) |
| unrelated | `unrelated.txt` (المفروض كله يطلع `other`) |

القواعد اتعدلت بعد ما v1 وv2 اتشافوا، فالرقم فيهم أحسن من الحقيقة.

**WRONG ACTIONS**: كام مرة النية أو الأداة أو النفي غلط والمساعد كان هينفذ من غير ما يسأل. لازم 0.

```powershell
python -m model3_intent.robustness
```

بيشيل "الـ"، ويبدّل حروف شبه بعض، ويكتب الأداة بحروف عربي، ويزوّد كلام زيادة، ويعلّم الجملة `uncertain`. الدقة بتقل، بس WRONG ACTIONS لازم يفضل 0. دي دوشة مصطنعة، مش بديل عن Whisper الحقيقي:

```powershell
python -m model3_intent.eval_transcripts outputs\wer\converted.csv
```

الأعمدة: `reference_text, whisper_text, intent, tool, negated`، و`uncertain` اختياري. `finetuning/evaluate_wer.py` بيطلّع الملف ده جاهز.

## الاختبارات

```powershell
python -m pytest model3_intent
```

## تجربة بالكتابة (من غير مايك)

```powershell
python test_assistant_text.py "هات الـ clamp" "ايوه"
```
