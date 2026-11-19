package com.moe4all.engine;

import android.content.Context;
import android.system.Os;
import java.io.*;
import java.security.MessageDigest;

/** Host libraries live in nativeLibraryDir; Hexagon ELF32 DSP skeletons are data
 * for FastRPC, not Android arm64 JNI libraries. Never load them with dlopen. */
final class NpuRuntime {
  private static boolean prepared;
  static synchronized void prepare(Context context) throws Exception {
    if(prepared)return;
    File directory=new File(context.getFilesDir(),"npu-runtime");
    if(!directory.isDirectory()&&!directory.mkdirs())throw new IOException("Cannot prepare NPU DSP directory");
    for(String name:new String[]{"libggml-htp-v73.so","libggml-htp-v75.so"}) {
      File target=new File(directory,name),partial=new File(directory,name+".partial");
      try(InputStream in=context.getAssets().open("npu/"+name)) {
        ByteArrayOutputStream memory=new ByteArrayOutputStream();byte[] block=new byte[65536];int n;
        while((n=in.read(block))!=-1)memory.write(block,0,n);
        byte[] bytes=memory.toByteArray();
        if(target.isFile()&&target.length()==bytes.length) {
          MessageDigest hash=MessageDigest.getInstance("SHA-256");
          try(InputStream old=new FileInputStream(target)){while((n=old.read(block))!=-1)hash.update(block,0,n);}
          if(MessageDigest.isEqual(hash.digest(),MessageDigest.getInstance("SHA-256").digest(bytes)))continue;
        }
        try(FileOutputStream out=new FileOutputStream(partial)){out.write(bytes);out.getFD().sync();}
        if(!partial.renameTo(target))throw new IOException("Cannot publish DSP library "+name);
      } catch(FileNotFoundException optional) { /* APK may be built without optional NPU support. */ }
    }
    Os.setenv("ADSP_LIBRARY_PATH",directory.getAbsolutePath()+";/vendor/lib/rfsa/adsp;/vendor/dsp;/dsp",true);
    prepared=true;
  }
}
