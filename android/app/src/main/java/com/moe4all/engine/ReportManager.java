package com.moe4all.engine;
import android.content.*;
import android.net.Uri;
import java.io.*;
import java.net.*;
import javax.net.ssl.HttpsURLConnection;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.concurrent.*;
import org.json.*;
/** Uploads only the user's explicitly confirmed, locally validated, immutable report. */
final class ReportManager {
  private final MainActivity activity;
  private final android.content.SharedPreferences prefs;
  private final ScheduledExecutorService poller=Executors.newSingleThreadScheduledExecutor();
  private ScheduledFuture<?> polling;
  private JSONObject progress=new JSONObject();
  private boolean sending;
  private static final String API="https://api.moe4all.com/v1";
  ReportManager(MainActivity activity){
    this.activity=activity;
    prefs=activity.getSharedPreferences("submissions",Context.MODE_PRIVATE);
  }
  private JSONArray queuePaths(){
    try{
      JSONArray list=new JSONArray(prefs.getString("queue","[]"));
      if(list.length()==0&&prefs.getBoolean("pending",false)&&!prefs.getString("path","").isEmpty())list.put(prefs.getString("path",""));
      return list;
    }
    catch(Exception e){
      return new JSONArray();
    }
  }
  synchronized boolean hasPending(){
    return queuePaths().length()>0;
  }
  synchronized void select(String path)throws Exception{
    if(sending)throw new Exception("Pause the current upload first");
    boolean allowed=path.equals(prefs.getString("path",""));
    JSONArray queue=queuePaths();
    for(int i=0;i<queue.length();i++)allowed|=path.equals(queue.getString(i));
    if(!allowed)throw new Exception("Unknown report");
    prefs.edit().putString("path",path).remove("session").apply();
    progress=new JSONObject().put("state","saved");
  }
  private void acknowledge(JSONObject receipt)throws Exception{
    String current=prefs.getString("path","");
    JSONArray old=queuePaths(),remaining=new JSONArray();
    for(int i=0;i<old.length();i++)if(!current.equals(old.getString(i)))remaining.put(old.getString(i));
    prefs.edit().putString("queue",remaining.toString()).putBoolean("pending",remaining.length()>0).putString("receipt",receipt.toString()).putString("receipt:"+receipt.getString("report_id"),receipt.toString()).remove("session").apply();
  }
  private File report()throws Exception{
    File file=new File(prefs.getString("path",""));
    File root=new File(activity.getFilesDir(),"reports");
    if(!file.getCanonicalPath().startsWith(root.getCanonicalPath()+File.separator)||!file.isFile()||file.length()<1||file.length()>131072)throw new Exception("报告不存在或超过 128 KiB / Report missing or exceeds 128 KiB");
    return file;
  }
  private byte[] bytes()throws Exception{
    try(FileInputStream in=new FileInputStream(report());ByteArrayOutputStream out=new ByteArrayOutputStream()){
      byte[] b=new byte[4096];
      int n;
      while((n=in.read(b))!=-1){
        if(out.size()+n>131072)throw new Exception("Report exceeds 128 KiB");
        out.write(b,0,n);
      }
      return out.toByteArray();
    }
  }
  private JSONObject decoded()throws Exception{
    return NativeBridge.invoke(new JSONObject().put("operation","decode_report").put("text",new String(bytes(),StandardCharsets.UTF_8)));
  }
  private String hash(byte[] bytes)throws Exception{
    StringBuilder value=new StringBuilder();
    for(byte b:MessageDigest.getInstance("SHA-256").digest(bytes))value.append(String.format(java.util.Locale.ROOT,"%02x",b&255));
    return value.toString();
  }
  synchronized void queue(String path)throws Exception{
    if(sending)throw new Exception("Pause the current submission before selecting another report");
    File file=new File(path);
    File root=new File(activity.getFilesDir(),"reports");
    if(!file.getCanonicalPath().startsWith(root.getCanonicalPath()+File.separator))throw new Exception("Invalid private report path");
    JSONArray queue=queuePaths();
    boolean known=false;
    for(int i=0;i<queue.length();i++)known|=path.equals(queue.getString(i));
    if(!known)queue.put(path);
    prefs.edit().putString("queue",queue.toString()).putString("path",path).putBoolean("pending",true).remove("session").apply();
    JSONObject decoded=decoded();
    NativeBridge.invoke(new JSONObject().put("operation","encode_report").put("kind",decoded.getString("kind")).put("payload",decoded.getJSONObject("payload")));
    progress=new JSONObject().put("state","saved");
  }
  synchronized JSONObject details()throws Exception{
    JSONObject data=decoded();
    JSONObject payload=data.getJSONObject("payload"),model=payload.optJSONObject("model");
    return new JSONObject().put("id",data.getString("id")).put("kind",data.getString("kind")).put("model",model==null?"":model.optString("name")).put("bytes",report().length()).put("pending",hasPending()).put("summary",summary(new String(bytes(),StandardCharsets.UTF_8)));
  }
  private JSONArray summary(String text){
    JSONArray lines=new JSONArray();
    for(String line:text.split("\n"))if(line.matches("summary-[0-9]{3}: .*")){
      lines.put(line.substring(13).trim());
      if(lines.length()==8)break;
    }
    return lines;
  }
  private JSONObject request(String method,String url,String token,byte[] body)throws Exception{
    HttpsURLConnection connection=(HttpsURLConnection)new URL(url).openConnection();
    connection.setInstanceFollowRedirects(false);
    connection.setConnectTimeout(15000);
    connection.setReadTimeout(20000);
    connection.setRequestMethod(method);
    connection.setRequestProperty("Accept","application/json");
    if(token!=null)connection.setRequestProperty("Authorization","Bearer "+token);
    try{
    if(body!=null){
      connection.setDoOutput(true);
      connection.setRequestProperty("Content-Type",url.endsWith("/report")?"text/plain; charset=utf-8":"application/json");
      connection.setFixedLengthStreamingMode(body.length);
      try(OutputStream out=connection.getOutputStream()){
        out.write(body);
      }
    }
      int status=connection.getResponseCode();
      InputStream input=status>=200&&status<300?connection.getInputStream():connection.getErrorStream();
      ByteArrayOutputStream out=new ByteArrayOutputStream();
      if(input!=null)try(InputStream in=input){
        byte[] buffer=new byte[4096];
        int n;
        while((n=in.read(buffer))!=-1){
          if(out.size()+n>131072)throw new Exception("Submission response too large");
          out.write(buffer,0,n);
        }
      }
      JSONObject result=new JSONObject(out.toString("UTF-8"));
      if(status<200||status>=300){
        JSONObject error=result.optJSONObject("error");
        throw new Exception("提交失败 / Submission failed (HTTP "+status+") · "+(error==null?result.optString("code","request_failed"):error.optString("code","request_failed"))+" · "+result.optString("request_id",""));
      }
      return result;
    }
    finally{
      connection.disconnect();
    }
  }
  JSONObject begin(boolean confirmed)throws Exception{
    if(!confirmed)throw new Exception("请先确认公开提交 / Confirm public submission first");
    synchronized(this){
      if(sending)return status();
      sending=true;
      EngineService.auxiliary.incrementAndGet();
      progress=new JSONObject().put("state","creating");
    }
    try{
      EngineService.start(activity);
      byte[] bytes=bytes();
      JSONObject payload=decoded();
      String fileHash=hash(bytes);
      JSONObject session=null;
      try{
        session=new JSONObject(prefs.getString("session","{}"));
        if(!session.has("expires_at")||java.time.Instant.parse(session.getString("expires_at")).toEpochMilli()<=System.currentTimeMillis()||!payload.getString("id").equals(session.optString("report_id"))||!fileHash.equals(session.optString("file_sha256")))session=null;
      }
      catch(Exception ignored){
        session=null;
      }
      if(session==null||!session.has("session_id")){
        JSONObject body=new JSONObject().put("kind",payload.getString("kind")).put("report_id",payload.getString("id")).put("file_sha256",fileHash).put("size_bytes",bytes.length).put("summary",summary(new String(bytes,StandardCharsets.UTF_8)));
        session=request("POST",API+"/upload-sessions",null,body.toString().getBytes(StandardCharsets.UTF_8));
        if(session.optInt("api_version")!=1||!"awaiting_verification".equals(session.optString("state"))||session.optString("session_token").isEmpty()||session.optInt("max_upload_bytes")<bytes.length)throw new Exception("Invalid submission session");
        session.put("report_id",payload.getString("id")).put("kind",payload.getString("kind")).put("file_sha256",fileHash).put("size_bytes",bytes.length);
        prefs.edit().putString("session",session.toString()).apply();
      }
      Uri url=Uri.parse(session.getString("verification_url"));
      if(!"https".equals(url.getScheme())||!"moe4all.com".equals(url.getAuthority())||!"/community/upload.html".equals(url.getPath())||url.getFragment()==null)throw new Exception("Invalid confirmation site");
      synchronized(this){
        if(!sending)return status();
        progress=new JSONObject().put("state","awaiting_verification");
        activity.open(url.toString());
        if(polling!=null)polling.cancel(false);
        polling=poller.scheduleWithFixedDelay(()->poll(),3,3,TimeUnit.SECONDS);
      }
      return status();
    }
    catch(Exception error){
      pause();
      throw error;
    }
  }
  private void poll(){
    try{
      JSONObject session;
      synchronized(this){
        if(!sending)return;
        if(EngineService.stopRequested){
          pause();
          return;
        }
        session=new JSONObject(prefs.getString("session","{}"));
      }
      byte[] bytes=bytes();
      if(!hash(bytes).equals(session.getString("file_sha256")))throw new Exception("Report changed; original upload cancelled");
      String base=API+"/upload-sessions/"+Uri.encode(session.getString("session_id"));
      JSONObject state=request("GET",base,session.getString("session_token"),null);
      if(state.optInt("api_version")!=1||!session.getString("kind").equals(state.optString("kind"))||!session.getString("report_id").equals(state.optString("report_id"))||!session.getString("file_sha256").equals(state.optString("file_sha256"))||bytes.length!=state.optInt("size_bytes"))throw new Exception("Submission session identity mismatch");
      String phase=state.getString("state");
      synchronized(this){
        progress=new JSONObject().put("state",phase);
      }
      activity.emit("upload",status());
      if("ready".equals(phase)||"uploaded".equals(phase)){
        synchronized(this){
          if(!sending)return;
          progress.put("state","uploading");
        }
        activity.emit("upload",status());
        JSONObject receipt=request("POST",base+"/report",session.getString("session_token"),bytes);
        String digest=receipt.optString("submitted_file_sha256",receipt.optString("file_sha256"));
        String status=receipt.optString("status");
        if(receipt.optInt("api_version")!=1||!session.getString("report_id").equals(receipt.optString("report_id"))||!session.getString("kind").equals(receipt.optString("kind"))||!session.getString("file_sha256").equals(digest)||!java.util.Arrays.asList("forwarding","pending_review","published","rejected","delivery_failed").contains(status))throw new Exception("Receipt identity mismatch");
        if(!status.equals("delivery_failed")&&!status.equals("rejected"))acknowledge(receipt);
        else prefs.edit().putString("receipt",receipt.toString()).putString("receipt:"+receipt.getString("report_id"),receipt.toString()).remove("session").apply();
        if("benchmark".equals(session.getString("kind"))&&!status.equals("delivery_failed")&&!status.equals("rejected"))activity.prefs.edit().putString("uploaded_version",decoded().getJSONObject("payload").optString("engine_version")).apply();
        synchronized(this){
          progress=new JSONObject().put("state",status).put("receipt_id",receipt.optString("receipt_id")).put("public_url",receipt.optString("public_url"));
        }
        pause();
        activity.emit("upload",status());
      }
      else if("cancelled".equals(phase)||"expired".equals(phase)){
        prefs.edit().remove("session").apply();
        pause();
        activity.emit("upload",status());
      }
    }
    catch(Exception e){
      synchronized(this){
        try{
          progress.put("state","failed").put("error",e.getMessage());
        }
        catch(Exception ignored){
        }
      }
      pause();
      activity.emit("upload",status());
    }
  }
  synchronized JSONObject status(){
    try{
      JSONArray paths=queuePaths(),reports=new JSONArray();
      String current=prefs.getString("path","");
      boolean found=false;
      for(int i=0;i<paths.length();i++){
        String path=paths.getString(i);
        if(new File(path).isFile()){
          reports.put(new JSONObject().put("path",path).put("name",new File(path).getName()).put("current",path.equals(current)));
          found|=path.equals(current);
        }
      }
      if(!found&&!current.isEmpty())reports.put(new JSONObject().put("path",current).put("name",new File(current).getName()).put("current",true));
      return new JSONObject(progress.toString()).put("active",sending).put("pending",hasPending()).put("has_receipt",prefs.contains("receipt")).put("reports",reports);
    }
    catch(Exception e){
      return new JSONObject();
    }
  }
  JSONObject receipt()throws Exception{
    JSONObject saved=new JSONObject(prefs.getString("receipt:"+decoded().getString("id"),"{}"));
    if(!saved.has("receipt_id"))throw new Exception("暂无回执 / No receipt yet");
    JSONObject value=request("GET",API+"/receipts/"+Uri.encode(saved.getString("receipt_id")),saved.getString("receipt_token"),null);
    if(!saved.getString("report_id").equals(value.optString("report_id"))||!saved.getString("kind").equals(value.optString("kind")))throw new Exception("Receipt identity mismatch");
    progress=new JSONObject().put("state",value.getString("status")).put("receipt_id",value.getString("receipt_id")).put("public_url",value.optString("public_url"));
    return status();
  }
  void close(){
    pause();
    poller.shutdownNow();
  }
  synchronized void pause(){
    if(sending)EngineService.auxiliary.decrementAndGet();
    sending=false;
    if(polling!=null)polling.cancel(false);
  }
  synchronized JSONObject github(boolean confirmed)throws Exception{
    if(!confirmed)throw new Exception("Confirm public submission first");
    JSONObject report=decoded();
    String kind=report.getString("kind"),id=report.getString("id"),ext=kind.equals("benchmark")?"m4b":"m4e";
    String file=(kind.equals("benchmark")?"benchmark-database":"error-database")+"/v1/"+report.getString("created_at_utc").substring(0,7)+"/"+id+"."+ext;
    String text=new String(bytes(),StandardCharsets.UTF_8);
    activity.clipboard(text);
    String value=text;
    String base="https://github.com/Headmaster218/MoE4All/new/main?filename="+Uri.encode(file)+"&message="+Uri.encode("data: add "+kind+" "+id)+"&value=";
    if((base+Uri.encode(value)).length()>7000)value="全选此内容（Ctrl+A），粘贴剪贴板中的报告（Ctrl+V）。点右上角 Commit changes，选择新分支，再点 Propose changes / Create pull request。\nSelect all of this text, paste the copied report, click Commit changes, choose a new branch, then Propose changes / Create pull request.\nAndroid: long-press → Select all → Paste.";
    activity.open(base+Uri.encode(value));
    return new JSONObject().put("opened",true).put("needs_manual_confirmation",true);
  }
  synchronized JSONObject share()throws Exception{
    String text=new String(bytes(),StandardCharsets.UTF_8);
    Intent intent=new Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_SUBJECT,report().getName()).putExtra(Intent.EXTRA_TEXT,text);
    activity.runOnUiThread(()->activity.startActivity(Intent.createChooser(intent,"分享报告 / Share report")));
    return new JSONObject().put("opened",true);
  }
}
