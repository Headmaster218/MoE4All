package com.moe4all.engine;
import android.app.*;
import android.content.*;
import android.os.*;
import org.json.*;
public final class EngineService extends Service {
  static final java.util.concurrent.atomic.AtomicInteger auxiliary=new java.util.concurrent.atomic.AtomicInteger();
  static volatile boolean stopRequested;
  private final java.util.concurrent.ScheduledExecutorService monitor=java.util.concurrent.Executors.newSingleThreadScheduledExecutor();
  public static void start(Context context){
    stopRequested=false;
    context.startForegroundService(new Intent(context,EngineService.class));
  }
  @Override public void onCreate(){
    super.onCreate();
    NotificationManager manager=getSystemService(NotificationManager.class);
    manager.createNotificationChannel(new NotificationChannel("engine","Local inference / 本地推理",NotificationManager.IMPORTANCE_LOW));
    Intent launch=new Intent(this,MainActivity.class);
    PendingIntent open=PendingIntent.getActivity(this,0,launch,PendingIntent.FLAG_IMMUTABLE);
    Intent stop=new Intent(this,EngineService.class).setAction("stop");
    PendingIntent action=PendingIntent.getService(this,1,stop,PendingIntent.FLAG_IMMUTABLE);
    startForeground(1,new Notification.Builder(this,"engine").setSmallIcon(com.moe4all.engine.R.drawable.icon).setContentTitle("MoE4All Engine").setContentText("On-device inference · 点击返回 / Tap to return").setContentIntent(open).setOngoing(true).addAction(new Notification.Action.Builder(null,"停止 / Stop",action).build()).build());
    monitor.scheduleWithFixedDelay(()->{
      try{
        if(auxiliary.get()==0&&"idle".equals(NativeBridge.app(new JSONObject().put("action","status")).optString("phase"))){
          stopForeground(STOP_FOREGROUND_REMOVE);stopSelf();
        }
      }
      catch(Exception ignored){
      }
    },3,3,java.util.concurrent.TimeUnit.SECONDS);
  }
  @Override public int onStartCommand(Intent intent,int flags,int id){
    if(intent!=null&&"stop".equals(intent.getAction()))stopEngine();
    return START_NOT_STICKY;
  }
  private void stopEngine(){
    stopRequested=true;
    new Thread(()->{
      try{
        NativeBridge.app(new JSONObject().put("action","unload"));while(!"idle".equals(NativeBridge.app(new JSONObject().put("action","status")).optString("phase")))Thread.sleep(100);
      }
      catch(Exception ignored){
      }
      stopForeground(STOP_FOREGROUND_REMOVE);stopSelf();
    },"engine-stop").start();
  }
  @Override public void onDestroy(){
    monitor.shutdownNow();
    super.onDestroy();
  }
  @Override public IBinder onBind(Intent intent){
    return null;
  }
}
