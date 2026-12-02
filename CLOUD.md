# Putting ConfPark on GitHub and the cloud

## 1. Push to GitHub (one time)
1. Create a free account at github.com, then **New repository** named `confpark` (public, no README).
2. Install Git (git-scm.com). In the project folder:
```bash
git init
git add .
git commit -m "ConfPark: initial release"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/confpark.git
git push -u origin main
```
3. Edit `CITATION.cff` and `LICENSE` with your real name, and replace `YOUR-USERNAME` in this repo's files.

## 2. What runs automatically in the cloud
| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | every push / pull request | runs the 8 unit tests on Python 3.10, 3.11, 3.12 + a quick benchmark; uploads results |
| `pages.yml` | every push to main | runs a benchmark, builds the interactive 3D viewer and publishes it as a website |
| `benchmark.yml` | manual (Actions tab -> Run workflow) | full benchmark with ML training (300+ episodes), uploads figures, JSON and GIF |

**Enable the website:** repo **Settings -> Pages -> Source: GitHub Actions**. After the first run it is live at
`https://YOUR-USERNAME.github.io/confpark/` - put this link in your report and slides.

Add a status badge to README.md:
`![CI](https://github.com/YOUR-USERNAME/confpark/actions/workflows/ci.yml/badge.svg)`

## 3. Other ways to run it in the cloud
* **Google Colab (free):** upload `notebooks/ConfPark_Colab.ipynb` to colab.research.google.com (File -> Upload) and run the cells.
* **GitHub Codespaces:** repo -> Code -> Codespaces -> Create. A browser VS Code opens; run `make full`.
* **Docker (any server / VM):** `docker build -t confpark .` then `docker run --rm -v $(pwd)/results:/app/results confpark`.
* **Plain server (AWS/Azure/GCP VM):** `git clone`, `pip install -r requirements.txt`, `python confpark.py --episodes 1000 --cal 300 --train 400 --ml --workers 8 --out results`.

## 4. Good research practice (makes the project publishable)
* Tag a release (`git tag v0.1.0 && git push --tags`) and archive it on **Zenodo** to get a citable DOI.
* Keep every number in your paper reproducible by a command in the Makefile; report seeds and episode counts.
* Use Git branches for experiments (`git checkout -b exp-intent-model`) and open pull requests so CI checks each change.
