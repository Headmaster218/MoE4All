package com.moe4all.engine;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import org.json.*;

final class AppUpdates {
  static JSONObject check(MainActivity activity)throws Exception{
    String current=((JSONObject)NativeBridge.value(new JSONObject().put("operation","version"))).getString("engine_version");
    HttpURLConnection connection=(HttpURLConnection)new URL("https://api.github.com/repos/Headmaster218/MoE4All/releases/latest").openConnection();
    connection.setConnectTimeout(8000);connection.setReadTimeout(8000);connection.setRequestProperty("Accept","application/vnd.github+json");connection.setRequestProperty("User-Agent","MoE4All-Android");
    try{
      if(connection.getResponseCode()!=200)throw new IOException("更新检查失败 / Update check HTTP "+connection.getResponseCode());
      ByteArrayOutputStream bytes=new ByteArrayOutputStream();
      try(InputStream in=connection.getInputStream()){byte[] buffer=new byte[8192];int count;while((count=in.read(buffer))!=-1){if(bytes.size()+count>256*1024)throw new IOException("Release metadata is too large");bytes.write(buffer,0,count);}}
      JSONObject release=new JSONObject(new String(bytes.toByteArray(),StandardCharsets.UTF_8));String tag=release.getString("tag_name"),latest=tag.replaceFirst("^(release-|v)","");
      boolean apk=false;JSONArray assets=release.optJSONArray("assets");if(assets!=null)for(int i=0;i<assets.length();i++)apk|=assets.getJSONObject(i).optString("name").toLowerCase(java.util.Locale.ROOT).endsWith(".apk");
      return new JSONObject().put("current",current).put("latest",latest).put("supported",apk).put("available",apk&&compare(latest,current)>0).put("notes",release.optString("body")).put("notes_url",release.getString("html_url"));
    }finally{connection.disconnect();}
  }
  static int compare(String left,String right){
    String[] a=left.split("[.-]"),b=right.split("[.-]");
    for(int i=0;i<3;i++){int x=i<a.length?number(a[i]):0,y=i<b.length?number(b[i]):0;if(x!=y)return Integer.compare(x,y);}return 0;
  }
  private static int number(String value){try{return Integer.parseInt(value);}catch(NumberFormatException ignored){return 0;}}
}
