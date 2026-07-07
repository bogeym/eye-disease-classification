# Dataset

This project uses the **OIA-ODIR** (Ophthalmic Image Analysis - Ocular Disease
Intelligent Recognition) fundus image dataset, restricted to four classes:

- `normal`
- `glaucoma`
- `diabetic_retinopathy`
- `armd` (Age-related Macular Degeneration)

Download the dataset and arrange it as:

```
data/
└── dataset/
    ├── normal/
    ├── glaucoma/
    ├── diabetic_retinopathy/
    └── armd/
```

Then either edit `DATA_DIR` in `src/config.py`, or set an environment
variable before running any script:

```bash
export EYE_DATA_DIR=/path/to/data/dataset
```

Dataset split used in the original project (see thesis Table 1):

| Class                  | Total | Train | Test |
|-------------------------|------:|------:|-----:|
| Healthy Fundus Images   |   966 |   859 |  107 |
| Glaucoma                |   905 |   805 |  100 |
| Diabetic Retinopathy    |   987 |   878 |  109 |
| ARMD                    |   459 |   408 |   51 |
| **Total**               | **3690** | **2952** | **369** |
