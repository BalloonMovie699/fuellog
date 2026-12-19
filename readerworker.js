'use strict';
// A helper that runs on one of the phone's other processor cores, so the pump-screen reading is split up and
// done side by side (see readPumpScreenFast in pumpreader.js). Jobs: 'net' = our trained digit finder,
// a number = one straightening angle of the bar-by-bar reading. Nothing leaves the phone.
self.window = self;
importScripts('digitmodel.js', 'pumpreader.js');
let photo = null, photoId = 0, netLoaded = false;
onmessage = async e => {
  const { id, bmp, job } = e.data;
  try {
    if (bmp) { if (photo && photo.close) photo.close(); photo = bmp; photoId = id; }   // free the last photo's memory
    if (id !== photoId) throw new Error('photo missing');
    let out;
    if (job === 'net') {
      if (!netLoaded) { importScripts('findernet.js', 'finder.js'); netLoaded = true; }
      out = await findDigitRowsAsync(photo);
    } else out = _pr.readingsAt(photo, null, job);
    postMessage({ id, out });
  } catch (err) { postMessage({ id, err: String(err && err.message || err) }); }
};
