package com.moe4all.engine;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import java.io.*;
import java.net.*;
import javax.net.ssl.HttpsURLConnection;
import org.json.*;
/** One bounded resumable download; model weights are never buffered in full. */
final class DownloadTask {
  private final MainActivity activity;
  private final android.content.SharedPreferences prefs;
  private volatile boolean paused,cancelled,running;
  private volatile HttpsURLConnection connection;
  private JSONObject view=new JSONObject();
  DownloadTask(MainActivity activity){
    this.activity=activity;
    prefs=activity.getSharedPreferences("download",0);
    try{
      view=new JSONObject(prefs.getString("view","{}"));
      if("running".equals(view.optString("state")))view.put("state","paused");
    }
    catch(Exception ignored){
    }
  }
  private File partial(){
    return new File(activity.getExternalFilesDir("models"),"download.part");
  }
  private File destination(){
    return new File(activity.getExternalFilesDir("models"),name());
  }
  synchronized String name(){
    return prefs.getString("name","model.gguf");
  }
  synchronized JSONObject status()throws Exception{
    return new JSONObject(view.toString());
  }
  synchronized JSONObject start(JSONObject request)throws Exception{
    if(running)throw new Exception("Pause or cancel the current download first");
    String name=request.getString("name"),url=request.getString("url");
    if(!name.matches("[A-Za-z0-9._+-]{1,180}")||!name.toLowerCase(java.util.Locale.ROOT).endsWith(".gguf"))throw new Exception("Use a GGUF filename");
    Uri uri=Uri.parse(url);
    if(!"https".equals(uri.getScheme())||uri.getHost()==null||uri.getUserInfo()!=null)throw new Exception("A public HTTPS model URL is required");
    if(partial().exists()&&!url.equals(prefs.getString("url","")))throw new Exception("Cancel the previous partial download first");
    if(new File(activity.getExternalFilesDir("models"),name).isFile())throw new Exception("This model already exists; choose another filename");
    String folder=request.optString("destination","");
    if(!folder.isEmpty()&&(!"content".equals(Uri.parse(folder).getScheme())||!android.provider.DocumentsContract.isTreeUri(Uri.parse(folder))))throw new Exception("请用选择目录按钮选择下载位置 / Choose the download folder using the folder picker");
    prefs.edit().putString("url",url).putString("name",name).putString("target",request.optString("target","model")).putString("destination",folder).apply();
    return resume();
  }
  synchronized JSONObject resume()throws Exception{
    if(running)return status();
    if(prefs.getString("url","").isEmpty())throw new Exception("Select a model first");
    paused=false;
    cancelled=false;
    running=true;
    view=new JSONObject().put("state","running").put("name",name()).put("target",prefs.getString("target","model")).put("bytes",partial().length());
    persist();
    EngineService.auxiliary.incrementAndGet();
    EngineService.start(activity);
    new Thread(this::transfer,"model-download").start();
    return status();
  }
  synchronized void pause(){
    paused=true;
    try{
      view.put("state","pausing");
      persist();
    }
    catch(Exception ignored){
    }
    HttpsURLConnection c=connection;
    if(c!=null)c.disconnect();
  }
  synchronized void cancel(){
    cancelled=true;
    paused=true;
    HttpsURLConnection c=connection;
    if(c!=null)c.disconnect();
    if(!running){
      partial().delete();
      prefs.edit().clear().apply();
      view=new JSONObject();
    }
  }
  private synchronized void persist(){
    prefs.edit().putString("view",view.toString()).apply();
    try{
      activity.emit("download",status());
    }
    catch(Exception ignored){
    }
  }
  private void transfer(){
    try{
      File part=partial();
      part.getParentFile().mkdirs();
      String url=prefs.getString("url","");
      long offset=part.length();
      String oldEtag=prefs.getString("etag","");
      if(offset>0&&oldEtag.isEmpty())offset=0;
      for(int redirect=0;redirect<=5;redirect++){
        connection=(HttpsURLConnection)new URL(url).openConnection();
        connection.setInstanceFollowRedirects(false);
        connection.setConnectTimeout(15000);
        connection.setReadTimeout(15000);
        if(offset>0){
          connection.setRequestProperty("Range","bytes="+offset+"-");
          if(!oldEtag.isEmpty())connection.setRequestProperty("If-Range",oldEtag);
        }
        int code=connection.getResponseCode();
        if(code>=300&&code<=399){
          String next=new URL(new URL(url),connection.getHeaderField("Location")).toString();
          connection.disconnect();
          if(!next.startsWith("https://"))throw new Exception("Unsafe download redirect");
          url=next;
          if(redirect==5)throw new Exception("Too many redirects");
          continue;
        }
        if(code!=200&&code!=206)throw new Exception("Download HTTP "+code);
        if(offset>0&&code!=206){
          offset=0;
        }
        if(code==206&&!connection.getHeaderField("Content-Range").startsWith("bytes "+offset+"-"))throw new Exception("Server returned an incorrect resume offset");
        long total=connection.getContentLengthLong();
        if(total>=0)total+=offset;
        String etag=connection.getHeaderField("ETag");
        if(etag==null||etag.startsWith("W/"))etag=connection.getHeaderField("Last-Modified");
        prefs.edit().putString("etag",etag==null?"":etag).apply();
        if(total>0&&total-offset>part.getParentFile().getUsableSpace()-128L*1024*1024)throw new Exception("Not enough storage for this model");
        long done=offset,last=0;
        try(InputStream in=connection.getInputStream();RandomAccessFile output=new RandomAccessFile(part,"rw")){
          if(offset==0)output.setLength(0);
          output.seek(offset);
          byte[] buffer=new byte[256*1024];
          int n;
          while(!paused&&!cancelled&&!EngineService.stopRequested&&(n=in.read(buffer))!=-1){
            output.write(buffer,0,n);
            done+=n;
            if((done-offset)%(2*1024*1024)<n&&part.getParentFile().getUsableSpace()<128L*1024*1024)throw new Exception("Storage reserve reached; partial download retained");
            if(System.currentTimeMillis()-last>500){
              synchronized(this){
                view.put("bytes",done).put("total",total);
                persist();
              }
              last=System.currentTimeMillis();
            }
          }
        }
        if(EngineService.stopRequested)paused=true;
        if(!paused&&!cancelled){
          if(total>0&&done!=total)throw new Exception("Incomplete model download");
          try(RandomAccessFile check=new RandomAccessFile(part,"r")){
            if(check.length()<32||check.readInt()!=0x47475546)throw new Exception("Downloaded file is not a GGUF model");
          }
          File dest=destination();
          if(dest.exists()||!part.renameTo(dest))throw new Exception("Could not finalize the download");
          JSONObject model=new JSONObject().put("uri",Uri.fromFile(dest).toString()).put("name",name());
          String folder=prefs.getString("destination","");
          if(!folder.isEmpty()){
            Uri tree=Uri.parse(folder),parent=android.provider.DocumentsContract.buildDocumentUriUsingTree(tree,android.provider.DocumentsContract.getTreeDocumentId(tree));
            Uri exported=android.provider.DocumentsContract.createDocument(activity.getContentResolver(),parent,"application/octet-stream",name());
            if(exported==null)throw new Exception("无法写入下载目录；已保留应用内副本 / Cannot write selected folder; the app copy is retained");
            try{export(exported);model=new JSONObject().put("uri",exported.toString()).put("name",name()).put("bytes",done);}
            catch(Exception error){try{android.provider.DocumentsContract.deleteDocument(activity.getContentResolver(),exported);}catch(Exception ignored){}throw error;}
            activity.completeModelSelection(null,model,prefs.getString("target","model"));
            dest.delete();
          }else activity.completeModelSelection(null,model,prefs.getString("target","model"));
          synchronized(this){
            view.put("state","complete").put("bytes",done).put("model",model);
          }
        }
        break;
      }
    }
    catch(Exception error){
      synchronized(this){
        try{
          view.put("error",error.getMessage()).put("state",paused?"paused":"failed");
        }
        catch(Exception ignored){
        }
      }
    }
    finally{
      if(connection!=null){
        connection.disconnect();
        connection=null;
      }
      EngineService.auxiliary.decrementAndGet();
      synchronized(this){
        running=false;
        try{
          if(cancelled){
            partial().delete();
            prefs.edit().clear().apply();
            view=new JSONObject().put("state","cancelled");
          }
          else if(paused)view.put("state","paused");
          persist();
        }
        catch(Exception ignored){
        }
      }
    }
  }
  void export(Uri uri)throws Exception{
    File source=destination();
    if(!source.isFile())throw new Exception("Complete the download before exporting");
    try(InputStream in=new FileInputStream(source);OutputStream out=activity.getContentResolver().openOutputStream(uri,"w")){
      if(out==null)throw new Exception("Cannot write selected location");
      byte[] buffer=new byte[256*1024];
      int n;
      while((n=in.read(buffer))!=-1)out.write(buffer,0,n);
    }
  }
}
