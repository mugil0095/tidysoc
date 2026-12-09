# Downloads Microsoft GUIDE from Kaggle into data/raw.
# Run only after agreeing to the dataset licence on its Kaggle page.
# Needs your own Kaggle API token in %USERPROFILE%\.kaggle\kaggle.json (never commit it).
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force data/raw | Out-Null
.\.venv\Scripts\python -m pip install -q kaggle
.\.venv\Scripts\kaggle datasets download -d Microsoft/microsoft-security-incident-prediction -p data/raw --unzip
Get-ChildItem data/raw
