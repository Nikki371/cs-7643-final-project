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
python3 test_runner
```

## Resources:
* https://www.researchgate.net/publication/393766236_A_Context-Aware_Neural_Network_for_the_Abstraction_and_Reasoning_Corpus_ARC
* https://arxiv.org/abs/2506.14276