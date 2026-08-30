============================================================
 PhyloVAE + Transformer encoder  -  Windows quick start
============================================================

This package runs the FULL experiment (200,000 iterations, the
paper's setting) for the Transformer encoder extension of PhyloVAE.
The DS1 data is already included, so there is no data-building step.

------------------------------------------------------------
 WHAT TO DO  (just double-click the .bat files in order)
------------------------------------------------------------

  1_setup.bat
        One-time setup. Creates a local Python environment and
        installs PyTorch and the other packages.
        (Downloads ~a few hundred MB; needs internet.)

  2_train_transformer_FULL.bat
        Trains the Transformer model for 200,000 iterations.
        A progress bar appears in the window.
        Checkpoints are saved every 50,000 iterations.
        Leave the window open until it says "finished".

  3_evaluate_transformer.bat
        Evaluates the trained model and prints the final
        marginal likelihood.

  Optional (only if you also want the original baseline to
  compare against):
        optional_2b_train_ggnn_FULL.bat
        optional_3b_evaluate_ggnn.bat

------------------------------------------------------------
 REQUIREMENTS
------------------------------------------------------------
  - Windows 10 / 11
  - Python 3.12 from python.org
    IMPORTANT: during install, tick "Add python.exe to PATH".
    Avoid Python 3.13+ (the ete3 library needs the old cgi
    module). If you must use 3.13+, 1_setup.bat installs a
    backport automatically.
  - Internet connection (for the one-time setup).
  - A GPU is optional. If you have an NVIDIA GPU it is detected
    and used automatically; otherwise it runs on the CPU.

------------------------------------------------------------
 HOW LONG DOES IT TAKE?
------------------------------------------------------------
  Training is 200,000 iterations.
    - GPU: typically ~1-3 hours.
    - CPU: many hours (leave it running overnight).
  The setup scripts already use all your CPU cores.

  Tip: to watch progress live, open the log file in Notepad:
    results\tde\DS1\rep_1\latent_dim_2_batch_size_10_n_particles_32_transformer_sum_full-transformer\final.log
  Look for lines starting with "Iter" and ">>>".

------------------------------------------------------------
 WHERE ARE THE RESULTS?
------------------------------------------------------------
  Everything is written under the "results" folder, e.g.:
    results\tde\DS1\rep_1\..._transformer_sum_full-transformer\
      final.log      <- metrics (lower bound, marginal likelihood)
      final.pt       <- trained model + EMA weights
      *.npy          <- saved numbers
      tb_log\        <- TensorBoard logs

------------------------------------------------------------
 CHANGING SETTINGS (optional)
------------------------------------------------------------
  The scripts use the defaults in config.yaml (DS1, rep 1,
  batch 10, K=32 particles, latent dim 2, 200,000 iterations).
  To change something, edit config.yaml, or append it on the
  command line inside the .bat file, for example:
      ... base.mode=train encoder.gnn_type=transformer ^
          optimizer.maxIter=50 base.datetime=quick-test
  (maxIter=50 gives a fast smoke test instead of the full run.)

  Transformer settings live under "encoder:" in config.yaml
  (n_heads, tf_layers, tf_ff_dim, tf_dropout, tf_struct_bias).

------------------------------------------------------------
 TROUBLESHOOTING
------------------------------------------------------------
  "python is not recognized"
        Python is not on PATH. Reinstall Python and tick
        "Add python.exe to PATH", then run 1_setup.bat again.

  "folder already exists" when training
        You already ran with the same tag. Either delete the old
        results folder, or change base.datetime in the .bat file
        (e.g. full-transformer2).

  Want to stop and restart
        Training does not auto-resume from a checkpoint; if you
        stop it, it starts over. Try to let it finish in one go.

  A detailed step-by-step version of this guide (with pictures
  of each command) is in:
        PhyloVAE_Transformer_Run_Guide_Windows.pdf

  What was implemented and why is documented in:
        IMPLEMENTATION.md

============================================================
 NOTE
============================================================
  This trains one dataset (DS1) at the full 200,000-iteration
  setting. Reproducing the paper's full benchmark also involves
  the other datasets (DS2-DS8) and the KL-divergence metric,
  which need the ground-truth files and are not included here.
============================================================
