.PHONY: reproduce

reproduce:
	python run_all.py --submission

.PHONY: smoke

smoke:
	python run_all.py --reuse-existing-results Results/rerun_manifest46 --output-dir Results/reproducibility_smoke --bootstrap 20 --permutations 20
