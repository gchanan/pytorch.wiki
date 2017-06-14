| Function        | Status      | Has fallback |
| ------------- | ------------- | ------------ |
| copy      | doesn't exist in autograd | N/A |
| apply     | doesn't exist in autograd | N/A |
| apply2    | doesn't exist in autograd | N/A |
| lt        | ? | yes |
| lt_       | doesn't exist in autograd | N/A |
| gt | ? | yes |
| gt_ | doesn't exist in autograd | N/A |
| le | ? | yes |
| le_ | doesn't exist in autograd | N/A |
| ge | ? | yes |
| ge_ | doesn't exist in autograd | N/A |
| eq | | |
| ne | | |
| ne_ | doesn't exist in autograd | |
| min | | |
| max | | |
| masked_fill | | |
| masked_copy_ | | |
| dist          | | |
| atan2 | | |
| atan2_ | doesn't exist in autograd | N/A |
| pow | | |
| pow_ | doesn't exist in autograd | N/A |
| lerp | | |
| lerp_ | doesn't exist in autograd | N/A |
| add | yes |  yes |
| add_ | yes | yes |
| sub | yes | yes |
| sub_ | yes | yes |
| mul      | done | yes|
| mul_ | only supports scalar multiplication | N/A |
| div | done | yes |
| div_ | only supports scalar multiplication | N/A |
| fmod | | |
| fmod_ | doesn't exist in autograd | N/A |
| remainder | | |
| remainder_ | doesn't exist in autograd | N/A |
| addmm | | |
| addmv | | |
| addr | | |
| addbmm | | |
| baddbmm | | |
| addcmul | | |
| addcmul_ | | |
| addcdiv | | |
| addcdiv_ | | |
