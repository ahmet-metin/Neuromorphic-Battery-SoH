import h5py,zipfile,io,json
z=zipfile.ZipFile('h509.zip');D={}
for k in z.namelist():
 with h5py.File(io.BytesIO(z.read(k))) as f:
  a={}
  def save(n,v):
   if isinstance(v,h5py.Dataset):a[n]=list(v.shape)
  f['model_weights'].visititems(save);D[k]=dict(size=z.getinfo(k).file_size,vars=a)
print(json.dumps(D))
