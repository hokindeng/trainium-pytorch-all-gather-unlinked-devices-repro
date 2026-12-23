# all_gather across device combinations (trn2.48xlarge)

`run.py` under `torchrun`, one run per row. A row is correct when every rank received `[1, 2, ..., world]` for both float32 and int64.

## 8 ranks on two devices

| devices | cores | linked according to `neuron-ls` | all_gather |
|---|---|---|---|
| 0, 1 | `0-7` | yes | correct |
| 0, 2 | `0,1,2,3,8,9,10,11` | no | **wrong on all 8 ranks** |
| 0, 3 | `0,1,2,3,12,13,14,15` | yes | correct |
| 0, 4 | `0,1,2,3,16,17,18,19` | yes | correct |
| 0, 5 | `0,1,2,3,20,21,22,23` | no | **wrong on all 8 ranks** |
| 0, 12 | `0,1,2,3,48,49,50,51` | yes | correct |
| 0, 15 | `0,1,2,3,60,61,62,63` | no | **wrong on all 8 ranks** |
| 1, 2 | `4-11` | yes | correct |
| 1, 5 | `4,5,6,7,20,21,22,23` | yes | correct |
| 2, 3 | `8-15` | yes | correct |
| 2, 6 | `8,9,10,11,24,25,26,27` | yes | correct |
| 3, 4 | `12-19` | no | **wrong on all 8 ranks** |
| 3, 7 | `12,13,14,15,28,29,30,31` | yes | correct |
| 4, 5 | `16-23` | yes | correct |
| 4, 8 | `16,17,18,19,32,33,34,35` | yes | correct |
| 5, 6 | `20-27` | yes | correct |
| 5, 10 | `20,21,22,23,40,41,42,43` | no | **wrong on all 8 ranks** |
| 6, 7 | `24-31` | yes | correct |
| 7, 8 | `28-35` | no | **wrong on all 8 ranks** |
| 8, 9 | `32-39` | yes | correct |
| 8, 12 | `32,33,34,35,48,49,50,51` | yes | correct |
| 9, 10 | `36-43` | yes | correct |
| 10, 11 | `40-47` | yes | correct |
| 11, 12 | `44-51` | no | **wrong on all 8 ranks** |
| 12, 13 | `48-55` | yes | correct |
| 13, 14 | `52-59` | yes | correct |
| 14, 15 | `56-63` | yes | correct |

Every linked pair tested is correct and every unlinked pair is wrong.

## Other layouts

| ranks | devices | cores | all_gather |
|---|---|---|---|
| 4 | 0 | `0-3` | correct |
| 4 | 11 | `44-47` | correct |
| 2 | 0 | `0-1` | correct |
| 16 | 0, 1, 2, 3 | `0-15` | correct |
| 16 | 8, 9, 10, 11 | `32-47` | correct |
| 16 | 2, 3, 4, 5 | `8-23` | correct |
| 16 | 10, 11, 12, 13 | `40-55` | correct |
| 32 | 0, 1, 2, 3, 4, 5, 6, 7 | `0-31` | correct |
| 32 | 4, 5, 6, 7, 8, 9, 10, 11 | `16-47` | correct |
| 64 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 | `0-63` | correct |
| 16 | 3, 4, 5, 6 | `12-27` | correct |
| 16 | 6, 7, 8, 9 | `24-39` | correct |
| 16 | 0, 1, 14, 15 | `0,1,2,3,4,5,6,7,56,57,58,59,60,61,62,63` | correct |

Sixteen ranks on four consecutive devices that include an unlinked neighbour pair (for example devices 2 to 5, where 3 and 4 are not linked) are correct, as are 32 and 64 ranks; the wrong results appear only with 8 ranks on two unlinked devices.

## Device links reported by `neuron-ls -j` (`connected_to`)

```
 0: [12, 3, 4, 1]
 1: [13, 0, 5, 2]
 2: [14, 1, 6, 3]
 3: [15, 2, 7, 0]
 4: [0, 7, 8, 5]
 5: [1, 4, 9, 6]
 6: [2, 5, 10, 7]
 7: [3, 6, 11, 4]
 8: [4, 11, 12, 9]
 9: [5, 8, 13, 10]
10: [6, 9, 14, 11]
11: [7, 10, 15, 8]
12: [8, 15, 0, 13]
13: [9, 12, 1, 14]
14: [10, 13, 2, 15]
15: [11, 14, 3, 12]
```
