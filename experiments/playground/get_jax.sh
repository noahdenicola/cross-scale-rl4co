#!/bin/bash

pip install jax==0.3.14 -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
pip install jaxlib==0.3.14 -f https://storage.googleapis.com/jax-releases/jax_releases.html
pip install jax[tpu] -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
