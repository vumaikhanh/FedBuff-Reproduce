# FedBuff reproduction v2 (follows Meta's FLSim, the authors' simulator)

## 0. Check the server
    nproc; free -g; nvidia-smi; python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"

## 1. Setup (once)
    cd fedbuff_v2
    python3 -m pip install --user torch torchvision numpy matplotlib   # if missing
    python3 prepare_data.py          # or copy cifar10.pt from Drive into data/
    python3 test_fedbuff.py          # 16 checks must PASS

## 2. Run (inside tmux, so closing VS Code / SSH does not kill it)
    tmux new -s fedbuff
    python3 run_all.py --phase 1 2 --jobs <N>          # N = number of CPU cores - 2
    #   GPU instead:  --device cuda --jobs 6
    # detach: Ctrl-b then d      re-attach later: tmux attach -t fedbuff

  Phase 1 = paper's Table 4 hyperparameters, 3 seeds (21 runs)
  Phase 2 = server-lr sweep around them, seed 0 (32 runs)
  then:   python3 run_all.py --phase 3 --jobs <N>    (seeds 1, 2 of the best)

  Progress:  ls results_v2 | wc -l      tail -f logs_v2/<run>.log
  Re-running the same command skips finished runs.

## 3. Tables and figures
    python3 summarize.py      # -> report/tables.md, report/*.png
