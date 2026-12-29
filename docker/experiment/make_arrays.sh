# Write the network arrays with the upstream script. Run in the demo image, in the folder made by make_flow.py.
# LAST is the number of the last image pair (default 199).
for k in plain comp; do
  mkdir -p /work/npy/$k
  for i in $(seq -f %06g 0 ${LAST:-199}); do echo "image/$i.png $k/$i.png label/$i.png"; done > all_$k.txt
  python3 /opt/rtmotseg/data/preprocess_npy.py --root=/work/images/ --pathfile=all_$k.txt --out=/work/npy/$k
  mv /work/npy/$k/Flo_all.npy /work/npy/$k.npy
done
mv /work/npy/plain/X_all.npy /work/npy/X.npy && mv /work/npy/plain/Y_all.npy /work/npy/Y.npy
