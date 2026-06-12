# Learning non--Markovian qubit dynamics

This repository contains the data, configuration files, and software used to learn the NMZ models trained and analyzed in the work "Data-Driven Learning of Non-Markovian Quantum Dynamics" [arxiv.org/2601.07934v2](#arxiv.org/2601.07934v2)

## How to Use

The experiments described in the paper can be run in this workspace using the included configuration files.  To run them:
1.  Open a terminal and go to the root directory
```console
cd <root directory of this workspace>
```
2.  Run the python script ```run_loocv.py```
```console
python3 main/run_loocv.py "config/<filename of configuration file>"
```