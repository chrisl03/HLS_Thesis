   KERNEL: JACOBI2D
   ITERATE: 16
   COUNT: 1 
   REPEAT: 16
   BOARDER: overlap
   input source(720, 1024)
   output product(0, 0) = (source(0, 0) + source(0, -1) + source(0, 1) + source(-1, 0) + source(1, 0)) / 5