# Vendored challenge entries

These three files are copied unmodified from
[`unitaryfoundation/qldpc-challenge`](https://github.com/unitaryfoundation/qldpc-challenge)
at commit `eea9cc4a`, where they are distributed under the Apache License 2.0
(see that repository's `LICENSE`). They are included so the tests and the
reproduction script run offline.

| file | entry | authors |
|---|---|---|
| `580-116-10.json` | `codes/580-116-10.json`, [[580,116,10]] | @brunosag |
| `600-120-8.json` | `codes/600-120-8.json`, [[600,120,8]], PR #11408 | @SohaibAli9 |
| `620-124-8.json` | `codes/620-124-8.json`, [[620,124,8]], PR #11409 | @SohaibAli9 |

The lift templates in `src/liftcert/data/` are derived from these files:
`base_580_116_10_Z29.json` is what `liftcert recover` returns for the 580 entry,
and the two `pr114xx_*.json` files are the relift parameters of the merged
entries (`research/candidates/fof-relift-1216/*.spec.json` in the challenge
repository).
