This code demonstrates chaotic behavior of the dynamical low-rank approximation for an advection equation and Vlasov-Poisson. Run e.g.

```
python compare.py --eps 0.0 --pert 0.000001 --r 10 --T 10  --problem adv --out adv-n128 --nx 128 --nv 128

python compare.py --eps 0.001 --eps2 0.001001 --r 40 --T 10 --t_start 32 --dt 0.2 --problem ts --out ts-start32-T10-r40-n256-bug --nx 256 --nv 256 --integrator bug
```

The unit tests (in the tests folder) can be run as follows

```
python -m unittest discover
```
