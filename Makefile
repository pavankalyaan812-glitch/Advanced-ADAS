.PHONY: install test quick full demo viewer docker
install:  ; pip install -r requirements.txt
test:     ; python -m pytest -q
quick:    ; python confpark.py --episodes 20 --cal 40 --out results
full:     ; python confpark.py --episodes 100 --cal 120 --ml --pareto --out results
demo:     ; python demo.py
viewer:   ; python make_3d.py confpark_3d.html
docker:   ; docker build -t confpark . && docker run --rm -v $$(pwd)/results:/app/results confpark
