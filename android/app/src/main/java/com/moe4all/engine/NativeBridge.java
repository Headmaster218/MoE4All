package com.moe4all.engine;
import java.nio.charset.StandardCharsets;
import org.json.*;
public final class NativeBridge {
  static {
    System.loadLibrary("c++_shared");
    System.loadLibrary("moe4all_android");
    System.loadLibrary("moe4all_jni");
  }
  private static native byte[] call(byte[] request);
  public static JSONObject invoke(JSONObject request)throws Exception{
    byte[] answer=call(request.toString().getBytes(StandardCharsets.UTF_8));
    if(answer==null)throw new Exception("Native bridge returned no response");
    JSONObject result=new JSONObject(new String(answer,StandardCharsets.UTF_8));
    if(!result.optBoolean("ok"))throw new Exception(result.optJSONObject("error")==null?"Native request failed":result.getJSONObject("error").optString("message","Native request failed"));
    return result.getJSONObject("result");
  }
  public static Object value(JSONObject request)throws Exception{
    byte[] answer=call(request.toString().getBytes(StandardCharsets.UTF_8));
    if(answer==null)throw new Exception("Native bridge returned no response");
    JSONObject result=new JSONObject(new String(answer,StandardCharsets.UTF_8));
    if(!result.optBoolean("ok"))throw new Exception(result.optJSONObject("error")==null?"Native request failed":result.getJSONObject("error").optString("message","Native request failed"));
    return result.get("result");
  }
  public static JSONObject app(JSONObject request)throws Exception{
    return invoke(new JSONObject().put("operation","app").put("request",request));
  }
}
