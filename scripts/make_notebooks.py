"""Writes notebooks/01_eda.ipynb and notebooks/colab_full_run.ipynb (re-runnable)."""

from pathlib import Path

import nbformat as nbf

EDA = [
    ("md", "# GUIDE exploratory analysis (incident sample)\nRuns on `data/processed/train_sample.parquet`. Figures go to `results/phase1/eda/`."),
    ("code", """import polars as pl, matplotlib.pyplot as plt
from pathlib import Path
OUT = Path('../results/phase1/eda'); OUT.mkdir(parents=True, exist_ok=True)
ev = pl.scan_parquet('../data/processed/train_sample.parquet')
inc = ev.group_by(['OrgId','IncidentId']).agg(
    pl.col('IncidentGrade').drop_nulls().mode().first().alias('grade'),
    pl.col('AlertId').n_unique().alias('n_alerts')).collect()
inc.height"""),
    ("md", "## Class balance (incidents)"),
    ("code", """bal = inc.group_by('grade').len().sort('len', descending=True)
print(bal)
plt.bar([str(g) for g in bal['grade']], bal['len']); plt.title('Incidents by grade')
plt.savefig(OUT/'class_balance.png', dpi=120, bbox_inches='tight'); plt.show()"""),
    ("md", "## Incident size (long tail)"),
    ("code", """plt.hist(inc['n_alerts'].to_numpy(), bins=50, log=True); plt.xlabel('alerts per incident')
plt.savefig(OUT/'incident_size.png', dpi=120, bbox_inches='tight'); plt.show()
inc['n_alerts'].describe()"""),
    ("md", "## Detectors per organisation"),
    ("code", """dpo = ev.group_by('OrgId').agg(pl.col('DetectorId').n_unique().alias('detectors')).collect()
plt.hist(dpo['detectors'].to_numpy(), bins=50, log=True); plt.xlabel('detectors per org')
plt.savefig(OUT/'detectors_per_org.png', dpi=120, bbox_inches='tight'); plt.show()"""),
    ("md", "## Grade by category (top 15)"),
    ("code", """gc = (ev.filter(pl.col('IncidentGrade').is_not_null())
      .group_by(['Category','IncidentGrade']).len().collect()
      .pivot(on='IncidentGrade', index='Category', values='len').fill_null(0))
gc = gc.with_columns(total=pl.sum_horizontal(pl.exclude('Category'))).sort('total', descending=True).head(15)
gc.drop('total').to_pandas().set_index('Category').plot.barh(stacked=True, figsize=(8,6))
plt.savefig(OUT/'grade_by_category.png', dpi=120, bbox_inches='tight'); plt.show()"""),
    ("md", "## Top MITRE techniques by grade"),
    ("code", """mt = (ev.select('IncidentGrade', t=pl.col('MitreTechniques').cast(pl.String).str.split(';'))
      .explode('t').filter(pl.col('t').is_not_null() & (pl.col('t') != ''))
      .group_by(['t','IncidentGrade']).len().collect().sort('len', descending=True))
mt.head(20)"""),
    ("md", "## Leakage check: remediation labels exist only for a few incidents"),
    ("code", """ev.select(pl.col('ActionGrouped').is_not_null().mean().alias('share_rows_with_action')).collect()"""),
]

COLAB = [
    ("md", "# triagecrew: full-data retrain on Colab (candidate v3)\n"
           "Trains on all of GUIDE's training data (the deployed v1 used a 25% sample) and writes a model folder the "
           "Space can load. Runs on Colab's free CPU runtime (Runtime -> Run all); roughly 30-60 min. "
           "You upload `triagecrew.zip` and your own Kaggle token file (`access_token` or `kaggle.json`) when asked; "
           "it is used only to download GUIDE and is not saved anywhere else. At the end `triagecrew_v3.zip` downloads: "
           "send it back to be checked and committed."),
    ("code", """from google.colab import files
up = files.upload()  # choose triagecrew.zip
# the same library versions as the Space, so the model's golden scores match there
!unzip -q -o triagecrew.zip -d triagecrew && cd triagecrew && pip install -q -e . "kaggle==2.2.5" -c models/phase1/requirements-lock.txt"""),
    ("code", """import os, shutil
up = files.upload()  # choose your Kaggle token file: access_token (newer) or kaggle.json
name = next(iter(up))
os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True)
dest = os.path.expanduser('~/.kaggle/' + ('kaggle.json' if name.endswith('.json') else 'access_token'))
shutil.move(name, dest); os.chmod(dest, 0o600)"""),
    ("code", """%cd /content/triagecrew
!kaggle datasets download -d Microsoft/microsoft-security-incident-prediction -p data/raw --unzip
!python -m triagecrew.data.convert
# the live incidents the Space replays (GUIDE's test split): the model's golden scores are taken on these
!python -c "import polars as pl; from triagecrew.data.columns import GUIDE_COLUMNS as C; pl.scan_parquet('data/processed/test.parquet').select(C).sort(['OrgId', 'IncidentId']).sink_parquet('data/processed/evidence_live.parquet', row_group_size=50_000)"
"""),
    ("code", """# all of GUIDE's training data; compared with v1 (models/phase1) on the same test incidents
!python -m scripts.retrain --version v3 --train data/processed/train.parquet"""),
    ("code", """!zip -qr triagecrew_v3.zip models/v3 results/phase4/v3 -x '*.parquet'
files.download('triagecrew_v3.zip')"""),
]


def _write(cells, path):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in cells]
    Path(path).write_text(nbf.writes(nb), encoding="utf-8")


if __name__ == "__main__":
    _write(EDA, "notebooks/01_eda.ipynb")
    _write(COLAB, "notebooks/colab_full_run.ipynb")
