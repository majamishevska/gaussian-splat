Gaussian Splatting Final Project

To run the code (ie. start training), cd into the cv-gaussian-splat directory and run
python train.py 

The results are stored under cv-gaussian-splat/render

Citations (additional relevant citations in final report paper): 

@Article{kerbl3Dgaussians,
      author       = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
      title        = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
      journal      = {ACM Transactions on Graphics},
      number       = {4},
      volume       = {42},
      month        = {July},
      year         = {2023},
      url          = {https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/}
}

All files in utils were taken directly from the above repo. The utils that we utilized were BasicPointCloud and l1 loss. 


@article{kerbl2023gaussian,
  title     = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
  author    = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
  journal   = {arXiv preprint arXiv:2308.04079},
  year      = {2023},
  url       = {https://arxiv.org/abs/2308.04079}
}

Info on COLMAP:
@inproceedings{schonberger2016structure,
  title     = {Structure-from-Motion Revisited},
  author    = {Sch{\"o}nberger, Johannes L. and Frahm, Jan-Michael},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {4104--4113},
  year      = {2016},
  doi       = {10.1109/CVPR.2016.445}
}

COLMAP Dataset: 
@misc{colmapdatasets,
  author = {Johannes L. Schönberger},
  title = {COLMAP Datasets},
  year = {2016},
  howpublished = {\url{https://demuc.de/colmap/datasets/}},
  note = {Accessed: 2025-05-14}
}