## Run instructions
```
conda config --append channels conda-forge
conda create --name cs-7643-final --file requirements.txt
conda activate cs-7643-final

```

```
conda install --force-reinstall -y -q --name cs-7643-final --file ../requirements.txt
```

```
clear && python3 -u test_runner.py | tee results.log
```

* Not good for variable inputs in the dataset.
* Task 5 takes too long because it is too much attention

## Resources:
* https://www.researchgate.net/publication/393766236_A_Context-Aware_Neural_Network_for_the_Abstraction_and_Reasoning_Corpus_ARC
* https://arxiv.org/abs/2506.14276