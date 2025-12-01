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