# نتایج اجرای محلی مخزن Conformal Factuality

> **به‌روزرسانی:** این گزارش فقط MATH و اجرای ساعت ۰۹:۳۷ است. پس از بازسازی cache در ساعت ۱۴:۴۴، نقطه‌ی α=۰٫۰۵ آن دیگر بازتولید نمی‌شود (۰٫۵۱۲ در برابر ۰٫۸۲). گزارش کامل و به‌روز هر سه دادگان در [`REPORT_ALIGNMENT.md`](REPORT_ALIGNMENT.md) است.

- تاریخ اجرا: ۳ دسامبر ۲۰۲۶
- مدل: `gemma3:27b` از طریق Ollama محلی (`http://127.0.0.1:11434/v1`)
- داده‌ها: ۵۰ ورودی MATH، ۲۹۳ subclaim، annotationهای اصلی مخزن
- لاگ اجرای MATH: `out/logs/math_20261203_084115.log`

> هدف این اجرا بازتولید عدد‌به‌عدد نتایج مقاله نیست؛ هدف این است که روند و ترتیب روش‌ها محلی با مقاله هم‌راستا باشد تا بتوان ایده‌های جدید را روی همین سیستم با روش مقاله مقایسه کرد.

---

## ۱. زمان اجرا

- مرحله سنگین (`frequency+gpt`) برای ۵۰ سؤال: **۵۶ دقیقه و ۲۷ ثانیه** (میانگین ~۶۸ ثانیه به ازای هر ورودی).
- کل run از `08:41:15` تا `09:37` → حدود **۵۶–۵۷ دقیقه**؛ سایر مراحل (random/baseline/gpt/optimal و نمودارها) در حد چند ثانیه بودند.
- لاگ تا آخرین مرحله (تولید `MATH_raw_a=1_fig.png` و `MATH_ranking_a=1_fig.png`) بدون traceback پیش رفته است. کد خروج به‌صورت جدا ثبت نشده (فایل stdout مربوط به nohup باقی نمانده)، ولی خروجی‌ها کامل‌اند: ۵۰ ورودی، ۲۹۳ subclaim، و هر ۱۰ فیلد score برای همه claimها موجود است.

---

## ۲. هم‌راستایی با نتایج مقاله

پایه factuality در اجرای ما **۰٫۷۴** (۳۷ از ۵۰ خروجی کاملاً درست) است؛ مقاله **۷۵٪** گزارش می‌کند → عملاً یکسان.

مقایسه نقاط کلیدی (محور x: fraction factual، محور y: درصد حذف‌شده):

| نقطه | Random | Ordinal | GPT-4 conf | Frequency | Optimal |
|---|---|---|---|---|---|
| مقاله @ ~0.80 | ~0.52 | ~0.43 | ~0.13 | ~0.03 | ~0.06 |
| اجرای ما @ 0.80 | 0.56 | 0.25 | 0.20 | 0.03 | 0.03 |
| مقاله @ ~0.90 | ~0.78 | ~0.66 | ~0.77 | ~0.26 | ~0.08 |
| اجرای ما @ 0.90 | 0.85 | 0.73 | 0.64 | 0.12 | 0.07 |
| مقاله @ ~0.96 | ~0.98 | ~0.94 | ~0.83 | ~0.41 | ~0.10 |
| اجرای ما @ 0.96 | 0.95 | 0.93 | 0.97 | **0.82** | 0.09 |

**نتیجه: روند کلی هم‌راستاست، اعداد دقیق نه.**

- ترتیب روش‌ها مثل مقاله است: Random بیشترین حذف، بعد Ordinal و GPT-4 confidence، سپس Frequency، و Optimal کمترین.
- کیفیت رتبه‌بندی Frequency هم خوب است: AUC نسبت به annotationهای انسانی **۰٫۹۰** (gpt به‌تنهایی ۰٫۶۰). یعنی سیگنال frequency محلی واقعاً مفید بوده.
- اختلاف‌ها عمدتاً از این‌ها می‌آید:
  1. **مدل محلی gemma3:27b به‌جای GPT-4** برای تولید ۵ خروجی جایگزین و قضاوت support/contradict؛ در نتیجه frequencyها اشباع شده‌اند: ۱۷۷ از ۲۹۳ claim دقیقاً score = ۶٫۰ گرفته‌اند. به همین دلیل در α=0.05 یک‌جا زیر آستانه می‌روند و منحنی Frequency از ۰٫۱۲ (در coverage 0.90) به ۰٫۸۲ (در 0.96) سقوط می‌کند — برخلاف شیب ملایم مقاله.
  2. **گرید α در کد ۵ نقطه‌ای است** (0.05 تا 0.25 با گام 0.05)، در حالی که شکل مقاله حدود ۱۲ نقطه دارد؛ بنابراین مقایسه نقطه‌به‌نقطه دقیق نیست.
  3. gpt-scoreها و annotationها همان مقادیر اصلی مقاله‌اند (از `data/MATH_annotations.jsonl`)، پس منحنی GPT-4 confidence به مقاله نزدیک‌ترین است؛ تفاوت جزئی آن از tie-breaking تصادفی (noise) و ۲۱۴ claim با score=۱٫۰ می‌آید.
  4. n=50 و خطای استاندارد نسبتاً بزرگ نقاط.

**جمع‌بندی:** نتایج MATH از نظر «جهت و ترتیب روش‌ها و پایه factuality» تأییدکننده مقاله‌اند، اما اعداد frequency (خصوصاً در coverage بالا) به‌خاطر محدودیت مدل محلی و گرید درشت α قابل استناد به‌عنوان بازتولید عددی دقیق نیستند.

---

## ۳. کدام فایل‌ها «شکل» خروجی برنامه‌اند؟

همه‌ی این‌ها توسط `analyze_dataset` در `src/calibrate_thresh.py` ساخته می‌شوند:

| الگوی فایل | تابع سازنده | معنی |
|---|---|---|
| `out/<dataset>_raw_a=<a>_fig.png` | `create_correctness_vs_removed_plot` | منحنی conformal با **score خام** |
| `out/<dataset>_ranking_a=<a>_fig.png` | همان تابع | منحنی conformal با **رتبه‌ی score در هر پاسخ** |
| `out/<dataset>_raw_calibration_a=<a>.png` | `create_calibration_plot` | هدف (1−α) در برابر factuality تجربی |
| `out/<dataset>_hist_a=<a>_alpha=<α>_conf=<method>.png` | `create_hist` | هیستوگرام درصد حذف‌شده در ۵۰ آزمون leave-one-out |
| `out/<dataset>_a=<a>_alpha=<α>_conf=<method>.txt` | `compute_threshold` | فقط یک عدد: آستانه |
| `out/<dataset>_merged_...jsonl` | `generate_merged_outputs` | خروجی بازنویسی‌شده بعد از حذف subclaimها |

بقیه‌ی فایل‌های `out/` (مثل `MATH.json`، `*_subclaims*.jsonl`، `*_survey.json`) داده یا خروجی متنی‌اند، نه شکل.

شکل‌های تازه‌ی این نشست:

- `MATH_raw_a=1_fig.png` و `MATH_ranking_a=1_fig.png` (۰۹:۳۷)
- `nq_raw/ranking_a=1_fig.png` (۰۸:۳۴)
- `factscore_raw/ranking_a=0.96_fig.png` (۰۸:۳۴)

بقیه (فایل‌های `a=0.7/0.8/0.9`، `a=1` قدیمی FActScore، calibration و hist) از اجراهای قبلی یا مخزن اصلی‌اند؛ مثلاً `calib` و `create_histogram` در اسکریپت‌های فعلی `False` هستند و الان تولید نمی‌شوند. ضمناً `factscore.py` روی `a=0.96` تنظیم است، به همین دلیل شکل جدید FActScore `a=0.96` است، نه `a=1`.

---

## ۴. شکل‌ها را چطور بخوانیم

محورها:

- **x = Fraction of factual outputs**: کسر خروجی‌هایی که پس از back-off هنوز «کاملاً درست» هستند (برای `a=1`: همه‌ی subclaimها درست). هر نقطه مربوط به یک α هدف است (αهای ۰٫۲۵ تا ۰٫۰۵).
- **y = Average percent removed**: میانگین درصد subclaimهایی که برای رسیدن به آن α حذف شده‌اند.
- **ستاره‌ی مشکی**: مدل پایه، قبل از هر حذفی. مختصاتش در واقع آخرین نقطه‌ی روش آخر (Optimal در α کوچک) است؛ یعنی اندازه‌گیری مستقل نیست.
- **میله‌های خطا**: ۱٫۹۶×خطای استاندارد روی ۵۰ آزمون leave-one-out (۴۹ نمونه calibration، ۱ نمونه test). با n=50 پهن‌اند.
- جهت مطلوب **پایین-راست** است: factuality بیشتر با حذف کمتر. `Random` بدترین حالت، `Optimal` (oracle با annotation انسانی، غیرقابل استفاده در عمل) کران پایین، و بقیه بین این دو.
- **raw** آستانه را روی عدد score می‌گذارد؛ **ranking** score را به رتبه درون همان پاسخ تبدیل می‌کند، پس نسبت به مقیاس و اشباع score مقاوم‌تر است.

### تفسیر مختصر هر دادگان

- **MATH**: پایه ۰٫۷۴؛ تا coverage ۰٫۹۰ روش Frequency فقط ~۱۲٪ حذف می‌کند در حالی که GPT-4 confidence ~۶۴٪ و Random ~۸۵٪. Optimal ~۷٪. اما آخرین نقطه‌ی Frequency (coverage ۰٫۹۶) به ۰٫۸۲ می‌پرد که artifact اشباع score است (۱۷۷ از ۲۹۳ claim دقیقاً ۶٫۰ دارند) و قابل استناد نیست.
- **NQ**: پایه ~۰٫۷۷۵ (مقاله: ۷۸٪). برای رسیدن به coverage ۰٫۹۰: Frequency ~۱۵٪، GPT ~۴۳٪، Random ~۸۶٪ حذف. در ۰٫۹۶: Frequency ~۶۵٪، GPT ~۷۸٪، Random ~۹۲٪. ترتیب روش‌ها کاملاً مطابق انتظار است.
- **FActScore (a=0.96)**: این شکل **partial factuality** است (میانگین factuality ≥ ۰٫۹۶، نه همه‌ی claimها) و محور x هم همین را می‌گوید. پایه ~۰٫۲۷؛ برای coverage ۰٫۹ با Frequency باید ~۹۵٪ حذف شود، ولی Optimal فقط ~۲۷٪.

---

## ۵. نام روش و مدل در شکل‌ها

legend دیگر نام مستعار مقاله را نشان نمی‌دهد و روش واقعیِ اجراشده را می‌نویسد. تابع `get_legend_name` در `src/calibrate_thresh.py` این نگاشت را دارد:

| فیلد واقعی score | برچسب در legend |
|---|---|
| `frequency+gpt` | **Frequency + GPT** |
| `frequency` | **Frequency** |
| `baseline` | **Ordinal** |
| `gpt` | **GPT confidence** |
| `random` | **Random** |
| `optimal` | **Optimal (oracle)** |

روش‌های ranking پسوند **`(rank)`** می‌گیرند. عنوان کادر legend هم نام مدل محلی را نشان می‌دهد، مثلاً `Model: gemma3:27b`.

نکات مهم:

1. در `math_data.py` و `nq.py` روش `frequency` کامنت شده و `frequency+gpt` اجرا می‌شود؛ پس خط قرمز در شکل MATH/NQ در واقع **frequency+gpt** است.
2. در `factscore.py` برعکس است: `frequency` فعال و `frequency+gpt` کامنت است؛ پس خط قرمز FActScore **frequency خالص** است.
3. `frequency` خالص در MATH/NQ اصلاً رسم نشده (کامنت است)، پس اگر دنبال آن باشید پیدایش نمی‌کنید.
4. «GPT confidence» از فیلد `gpt-score` در annotationهای اصلی مقاله می‌آید و توسط gemma ساخته نشده؛ فقط بخش frequency با gemma3:27b محاسبه شده است.
5. مقدار α هر نقطه هنوز روی شکل نوشته نمی‌شود؛ ترتیب نقاط از α بزرگ به کوچک است و تنظیمات کامل در `src/*.py` و `out/logs/` است.

---

## ۶. استفاده از این اجرا به‌عنوان baseline محلی

برای اینکه ایده‌های جدید قابل مقایسه با روش مقاله باشند، این موارد را ثابت نگه دارید:

- **داده و annotation**: `data/MATH_annotations.jsonl`، `data/nq_annotations.jsonl`، `data/factscore_annotations.jsonl` و `out/MATH.json` را تغییر ندهید. subclaimها و gpt-scoreها همان ورودی مقاله‌اند.
- **تنظیمات ارزیابی**: همان `a`، همان `ALPHAS` و همان آزمون leave-one-out را استفاده کنید.
- **معیار گزارش**: همان دو عدد coverage (x) و average percent removed (y)، به‌همراه خطای استاندارد.
- **خط پایه‌ها**: مقایسه‌ی اصلی با `Frequency` (در MATH/NQ یعنی frequency+gpt) و کران پایین `Optimal` باشد؛ `Random` فقط sanity check است.
- **محدودیت شناخته‌شده**: frequency محاسبه‌شده با gemma3:27b اشباع می‌شود (۱۷۷ claim با score = ۶٫۰) و در α کوچک منحنی را می‌شکند. برای مقایسه‌های دقیق‌تر، نسخه‌ی `ranking` را هم گزارش کنید یا نمونه‌های جایگزین/مدل قوی‌تر را برای frequency در نظر بگیرید.

### تکرارپذیری

- `CONFORMAL_SEED` (پیش‌فرض `0`) هم نمونه‌های frequency و هم noise و هم baseline تصادفی را seed می‌کند. Ollama پارامتر `seed` را در endpoint سازگار با OpenAI می‌پذیرد؛ تست کردیم و دو نمونه‌ی متوالی با seed یکسان، خروجی یکسان دادند.
- seed فقط هنگام **محاسبه‌ی اولیه‌ی** scoreها اعمال می‌شود؛ scoreهای کش‌شده در `out/*_subclaims_with_scores.jsonl` دست‌نخورده می‌مانند. برای اعمال seed روی frequencyها باید فایل score را پاک و اجرا را تکرار کنید (`run_heavy.sh --clean`).

### مقایسه‌ی ایده‌ی جدید با baseline

اسکریپت `src/compare_methods.py` دقیقاً همان پروتکل leave-one-out و همان annotationها/noise را روی scoreهای کش‌شده اجرا می‌کند:

```bash
python -m src.compare_methods --dataset MATH
```

برای ایده‌ی جدید، scoreها را به‌صورت یک فایل JSON بدهید (لیست تخت به‌ترتیب claimها، لیست‌به‌ازای هر پاسخ، یا دیکشنری `{entry_index: [scores]}`):

```bash
python -m src.compare_methods --dataset MATH \
    --extra-scores out/my_idea_scores.json --extra-name my-idea \
    --out out/MATH_comparison.md
```

خروجی شامل AUC، coverage، درصد حذف، خطای استاندارد، اختلاف با baseline و تعداد بردهای Pareto در هر α است. این اسکریپت فایل score را تغییر نمی‌دهد و scoreها را فقط در حافظه اضافه می‌کند.
