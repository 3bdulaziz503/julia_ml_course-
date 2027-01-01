# مسار تعلم الآلة باستخدام Julia

مشروع تعليمي تطبيقي باللغة العربية، يرافق سلسلة
[Tutorial Series 05 | Julia Machine Learning for Beginners](https://www.youtube.com/playlist?list=PLhQ2JMBcfAsi76O13sJzk4LXA_mu5sd9E).

تتكون السلسلة من 11 درساً متاحاً في المسار الحالي، مع الحفاظ على ترقيم الحلقات الأصلي.

يهدف المشروع إلى تحويل المفاهيم النظرية والرياضية إلى تطبيقات عملية باستخدام لغة Julia، مع توثيق التجارب والنتائج ومتابعة تطور المشروع باستخدام Git وGitHub.

## نواتج التعلم

بنهاية المسار ستتمكن من:

- شرح الفرق بين التعلم المُشرف وغير المُشرف والتعلم المعزز.
- بناء نماذج الانحدار والتصنيف والتجميع.
- تقييم نتائج نماذج تعلم الآلة.
- فهم مكونات الشبكات العصبية.
- فهم عمليات Markov Decision Process (MDP) وQ-learning.
- تنفيذ التجارب العملية وتحليل نتائجها باستخدام Julia.

## ترتيب الدروس

| المرحلة | الموضوع | الدرس |
|---|---|---|
| 1 | مقدمة في تعلم الآلة | 05x01 |
| 2 | الانحدار الخطي Linear Regression | 05x02 |
| 3 | الانحدار اللوجستي Logistic Regression | 05x03 |
| 4 | Naive Bayes | 05x04 |
| 5 | Decision Trees, Random Forest, AdaBoost | 05x06 |
| 6 | KNN وk-D Tree | 05x07 |
| 7 | Neural Networks باستخدام Flux.jl | 05x08 و05x09 |
| 8 | K-means Clustering | 05x10 |
| 9 | PCA | 05x11 |
| 10 | Markov Decision Process (MDP) | 05x12 |
| 11 | SARSA وQ-learning | 05x13 |

الحلقة 05x05 غير ظاهرة في القائمة المتاحة، لذلك لا نفترض محتواها.

## هيكل المشروع

```text
julia_ml_course/
├── .gitignore
├── Project.toml
├── README.md
│
├── data/
│
├── experiments/
│
├── lessons/
│   ├── Lesson 01 Training and Testing.jl
│   ├── Lesson 02 Linear Regression.jl
│   ├── lesson-01-introduction-to-machine-learning.md
│   └── lesson-02-linear-regression.md
│
├── reports/
│
├── src/
│   ├── gradient_descent.jl
│   ├── linear_regression.jl
│   ├── linear_regression_model.jl
│   ├── linear_regression_mse.jl
│   └── linear_regression_parameters.jl
│
└── tests/
```

### تنظيم ملفات المشروع

- `lessons/`: ملفات الدروس التعليمية وتوثيق المفاهيم والنتائج.
- `src/`: التطبيقات البرمجية المنفصلة لكل تجربة.
- `data/`: ملفات البيانات المستخدمة في التجارب.
- `experiments/`: التجارب الإضافية.
- `tests/`: اختبارات الكود.
- `reports/`: التقارير والنتائج.

## بيئة العمل

- Julia 1.12.6
- Git
- GitHub

يتطلب المسار Julia 1.9 أو أحدث.

### تشغيل التطبيقات

تُنفذ الأوامر التالية من المجلد الرئيسي للمشروع.

**Lesson 01 — Training and Testing**

```powershell
julia --project=. src/linear_regression.jl
```

**Lesson 02 — Linear Regression**

```powershell
julia --project=. src/linear_regression_parameters.jl
julia --project=. src/linear_regression_mse.jl
julia --project=. src/gradient_descent.jl
julia --project=. src/linear_regression_model.jl
```

## المكتبات

سيتم إضافة المكتبات تدريجياً حسب احتياجات الدروس والتطبيقات.

### مكتبات Julia القياسية

- `Statistics`: العمليات الإحصائية وحساب المتوسط ومقاييس الخطأ.
- `Random`: توليد الأعداد العشوائية والتحكم في البذور العشوائية.

### المكتبات الخارجية المستخدمة أو المستهدفة

- `DataFrames.jl`
- `CSV.jl`
- `GLM.jl`
- `StatsBase.jl`
- `Plots.jl`
- `Flux.jl`
- `Clustering.jl`

## منهجية الدراسة

سيتم اتباع الخطوات التالية في كل درس:

1. مشاهدة الفيديو التعليمي.
2. دراسة المفاهيم النظرية والرياضية.
3. تنفيذ التطبيق باستخدام Julia.
4. تشغيل الأكواد والاختبارات والتحقق من النتائج.
5. توثيق المفاهيم والتطبيقات والنتائج.
6. حفظ التقدم باستخدام Git وGitHub.

## المشروع الختامي

إنشاء تقرير يقارن ثلاثة مصنفات على بيانات صغيرة موثقة المصدر.

يتضمن المشروع:

- تحديد المشكلة.
- تنظيف البيانات.
- تقسيم البيانات بصورة ثابتة.
- تدريب النماذج.
- مقارنة مقاييس الأداء.
- تحليل القيود والتحيز المحتمل.

يمكن إضافة تجربة غير مُشرفة أو تجربة تعلم معزز كامتداد اختياري.

## لغة المشروع

- ملف README: اللغة العربية.
- توثيق الدروس بصيغة Markdown: اللغة الإنجليزية.
- أسماء الملفات والمتغيرات والمصطلحات البرمجية: اللغة الإنجليزية.
- الأكواد والتطبيقات: Julia.
