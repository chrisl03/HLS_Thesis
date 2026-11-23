   KERNEL: JACOBI2D
   ITERATE: 4
   COUNT: 1 
   REPEAT: 4
   BOARDER: overlap
   input source(720, 1024)
   output product(0, 0) = (source(0, 0) + source(0, -1) + source(0, 1) + source(-1, 0) + source(1, 0)) / 5