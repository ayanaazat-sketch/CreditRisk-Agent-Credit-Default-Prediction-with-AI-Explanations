# Home Credit application data

The experiment uses the 2018 Home Credit Default Risk competition training table. TARGET is the observed competition outcome. SK_ID_CURR is a coded application identifier. The classifier excludes both from its inputs. The age of the dataset limits its relevance to a present-day population. [Competition data](https://www.kaggle.com/competitions/home-credit-default-risk/data)

The official distribution may require signing in and accepting the competition terms. For the local 11 December source check, a publicly accessible copy was retrieved from a fixed revision of a Hugging Face dataset mirror. The mirror reports a 166,133,370-byte CSV with SHA-256 `52e96b895b1112e1c853f670e58372719c8441c5ed1c57ac2f7fad559d784f5f`. The downloaded bytes matched that hash. [Mirror snapshot](https://huggingface.co/datasets/Rohanerk/home-credit-default-risk/blob/a046610bcfef461dc7f9c809813bf91b3e071970/application_train.csv)

The reference file contains 307,511 rows, 122 columns, 307,511 distinct application IDs and 24,825 recorded defaults. Only a subset of columns is used for modelling. All 30 outcomes and all 150 displayed feature values in the stored explanation sheet matched their source records. This comparison checks the source of the recorded inputs. A model must also be trained to verify predicted scores, SHAP contributions and aggregate AUC independently. [Recorded file check](../eval/results/source_check.json)

Place the CSV at `data/application_train.csv` for local use. To verify it from the repository root:

```sh
python scripts/check_source_data.py data/application_train.csv
```

The source CSV, trained model and full holdout are excluded from the project archive. To build a small synthetic dataset for a demonstration, use `python scripts/make_sample_data.py`.
