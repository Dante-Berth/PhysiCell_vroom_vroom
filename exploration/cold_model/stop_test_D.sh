#!/bin/bash
# usage: stop_test_D.sh WORKTREE OUTBASE   (two instances, P-cores 8,10,0 and 2,4,6; fast reformation, horizon 6000 min)
export RATES="0,2e-3,6e-3"
export POLICIES="0=P/|1=P/0:1.0|2=P/0:0.5|3=P/0:0.5,2000:0.5,4000:0.5|4=P/0:0.5,1000:0.5,2000:0.5,3000:0.5,4000:0.5,5000:0.5|5=P/0:1.0,3000:1.0|6=P/0:2.0|7=C/240,60,0.5|8=C/240,20,0.5|9=C/240,20,1.0|10=C/120,5,0.5"
cd "$(dirname "$0")"
nohup python3 stop_test_C.py $1 $2/stopD1 1 8,10,0 6000 > $2/stopD1.log 2>&1 &
TAG=b nohup python3 stop_test_C.py $1 $2/stopD2 2 2,4,6 6000 > $2/stopD2.log 2>&1 &
