"""Regenerate each component of the calibrated ranker with its specified BLAS setting."""
import os
import sys
from pathlib import Path
stage = sys.argv[1]
os.environ['OPENBLAS_NUM_THREADS'] = '2' if stage == 'base' else '1'
import numpy as np
import recommend
from autoencoder import predict as denoising_scores
from adapt import candidates
x,y,q,ids,vectors,graph = recommend.load_inputs()
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
if stage=='base':
    np.save(out/'base.npy',recommend.predict(x,y,q,vectors,graph))
elif stage=='denoise':
    np.save(out/'denoise.npy',denoising_scores(x,y,q,vectors))
elif stage=='adapt':
    base=np.load(out/'base.npy')
    score=candidates(x,y,q,base)
    np.save(out/'moment.npy',score['moment0.65'])
    np.save(out/'style.npy',score['style0.65'])
else:
    raise ValueError(stage)
