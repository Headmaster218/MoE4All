// Standalone Windows experiment. Uses the GPU driver's existing OpenCL ICD;
// does not change clocks, voltage, power limits, or the engine configuration.
// Build with the inbox .NET Framework C# compiler, no NuGet packages.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

internal static class GpuKeepalive
{
    private const string Dll = "OpenCL.dll";
    [DllImport(Dll)] private static extern int clGetPlatformIDs(uint n, IntPtr[] values, out uint count);
    [DllImport(Dll)] private static extern int clGetDeviceIDs(IntPtr platform, ulong kind, uint n, IntPtr[] values, out uint count);
    [DllImport(Dll)] private static extern int clGetDeviceInfo(IntPtr device, uint key, UIntPtr size, byte[] data, out UIntPtr actual);
    [DllImport(Dll)] private static extern IntPtr clCreateContext(IntPtr properties, uint n, IntPtr[] devices, IntPtr callback, IntPtr user, out int error);
    [DllImport(Dll)] private static extern IntPtr clCreateCommandQueue(IntPtr context, IntPtr device, ulong flags, out int error);
    [DllImport(Dll)] private static extern IntPtr clCreateProgramWithSource(IntPtr context, uint n, IntPtr[] strings, IntPtr lengths, out int error);
    [DllImport(Dll)] private static extern int clBuildProgram(IntPtr program, uint n, IntPtr[] devices, string options, IntPtr callback, IntPtr user);
    [DllImport(Dll)] private static extern int clGetProgramBuildInfo(IntPtr program, IntPtr device, uint key, UIntPtr size, byte[] data, out UIntPtr actual);
    [DllImport(Dll)] private static extern IntPtr clCreateKernel(IntPtr program, string name, out int error);
    [DllImport(Dll)] private static extern IntPtr clCreateBuffer(IntPtr context, ulong flags, UIntPtr size, IntPtr host, out int error);
    [DllImport(Dll, EntryPoint="clSetKernelArg")] private static extern int BufferArg(IntPtr kernel, uint index, UIntPtr size, ref IntPtr value);
    [DllImport(Dll, EntryPoint="clSetKernelArg")] private static extern int UIntArg(IntPtr kernel, uint index, UIntPtr size, ref uint value);
    [DllImport(Dll)] private static extern int clEnqueueNDRangeKernel(IntPtr queue, IntPtr kernel, uint dim, IntPtr offset, UIntPtr[] global, UIntPtr[] local, uint waits, IntPtr waitList, IntPtr[] result);
    [DllImport(Dll)] private static extern int clFinish(IntPtr queue);
    [DllImport(Dll)] private static extern int clGetEventProfilingInfo(IntPtr evt, uint key, UIntPtr size, out ulong value, IntPtr actual);
    [DllImport(Dll)] private static extern int clReleaseEvent(IntPtr value);
    [DllImport(Dll)] private static extern int clReleaseMemObject(IntPtr value);
    [DllImport(Dll)] private static extern int clReleaseKernel(IntPtr value);
    [DllImport(Dll)] private static extern int clReleaseProgram(IntPtr value);
    [DllImport(Dll)] private static extern int clReleaseCommandQueue(IntPtr value);
    [DllImport(Dll)] private static extern int clReleaseContext(IntPtr value);

    private static volatile bool stopping;
    private static volatile bool paused;
    private static readonly ManualResetEvent stopEvent = new ManualResetEvent(false);
    private static void Check(int result, string operation)
    {
        if (result != 0) throw new InvalidOperationException(operation + ": OpenCL error " + result);
    }

    private sealed class Device
    {
        public IntPtr Id;
        public int Index;
        public string Name;
        public uint Vendor, Units;
        public ulong Memory;
        public int Bus = -1;
        public bool IsXtx { get { return Name.Contains("7900 XTX") || (Name == "gfx1100" && Vendor == 0x1002 && (Units == 48 || Units == 96) && Memory >= 20UL * 1024 * 1024 * 1024); } }
        public override string ToString()
        {
            return "OpenCL " + Index + ": " + (IsXtx ? "RX 7900 XTX / " : "") + Name +
                " | " + (Memory / 1073741824.0).ToString("F1") + " GiB" +
                (Bus < 0 ? "" : " | PCI bus " + Bus);
        }
    }

    private static byte[] Info(IntPtr device, uint key, int size)
    {
        byte[] bytes = new byte[size]; UIntPtr actual;
        Check(clGetDeviceInfo(device, key, (UIntPtr)size, bytes, out actual), "device info");
        return bytes;
    }

    private static List<Device> Enumerate()
    {
        uint n;
        Check(clGetPlatformIDs(0, null, out n), "platform count");
        IntPtr[] platforms = new IntPtr[n];
        Check(clGetPlatformIDs(n, platforms, out n), "platform list");
        List<Device> result = new List<Device>();
        foreach (IntPtr platform in platforms)
        {
            int rc = clGetDeviceIDs(platform, 4, 0, null, out n);
            if (rc == -1) continue;
            Check(rc, "GPU count");
            IntPtr[] devices = new IntPtr[n];
            Check(clGetDeviceIDs(platform, 4, n, devices, out n), "GPU list");
            foreach (IntPtr handle in devices)
            {
                byte[] name = Info(handle, 0x102b, 512);
                Device d = new Device { Id = handle, Index = result.Count,
                    Name = Encoding.UTF8.GetString(name).Split('\0')[0],
                    Vendor = BitConverter.ToUInt32(Info(handle, 0x1001, 4), 0),
                    Units = BitConverter.ToUInt32(Info(handle, 0x1002, 4), 0),
                    Memory = BitConverter.ToUInt64(Info(handle, 0x101f, 8), 0) };
                byte[] topology = new byte[24]; UIntPtr actual;
                if (d.Vendor == 0x1002 && clGetDeviceInfo(handle, 0x4037, (UIntPtr)24, topology, out actual) == 0 && BitConverter.ToUInt32(topology, 0) == 1)
                    d.Bus = topology[21];
                result.Add(d);
            }
        }
        return result;
    }

    private sealed class Worker : IDisposable
    {
        private const string Source = @"
__attribute__((reqd_work_group_size(WG_SIZE, 1, 1)))
__kernel void keepalive(__global uint *out, uint rounds) {
    uint id = get_global_id(0), x = id + 1;
    for (uint i = 0; i < rounds; ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    }
    out[id] = x;
}";
        public readonly Device Device;
        public uint Rounds;
        public double CalibrationUs;
        public long Jobs;
        public long IntervalTicks, IntervalCount;
        public Exception Error;
        private IntPtr context, queue, program, kernel, buffer;
        private readonly UIntPtr[] shape;
        private Thread thread;
        private readonly int sleepMs;

        public Worker(Device device, double targetUs, int interval, int threads, int forcedRounds)
        {
            Device = device; sleepMs = interval;
            shape = new[] { (UIntPtr)threads };
            try
            {
                int rc; IntPtr[] devices = { device.Id };
                context = clCreateContext(IntPtr.Zero, 1, devices, IntPtr.Zero, IntPtr.Zero, out rc); Check(rc, "create context");
                queue = clCreateCommandQueue(context, device.Id, 2, out rc); Check(rc, "create queue");
                IntPtr source = Marshal.StringToHGlobalAnsi(Source.Replace("WG_SIZE", threads.ToString(System.Globalization.CultureInfo.InvariantCulture)));
                try { program = clCreateProgramWithSource(context, 1, new[] { source }, IntPtr.Zero, out rc); Check(rc, "create program"); }
                finally { Marshal.FreeHGlobal(source); }
                rc = clBuildProgram(program, 1, devices, "-cl-std=CL1.2", IntPtr.Zero, IntPtr.Zero);
                if (rc != 0)
                {
                    byte[] log = new byte[16384]; UIntPtr actual;
                    clGetProgramBuildInfo(program, device.Id, 0x1183, (UIntPtr)log.Length, log, out actual);
                    throw new InvalidOperationException("Build kernel: " + Encoding.UTF8.GetString(log).TrimEnd('\0'));
                }
                kernel = clCreateKernel(program, "keepalive", out rc); Check(rc, "create kernel");
                buffer = clCreateBuffer(context, 1, (UIntPtr)256, IntPtr.Zero, out rc); Check(rc, "create buffer");
                Check(BufferArg(kernel, 0, (UIntPtr)IntPtr.Size, ref buffer), "bind buffer");
                List<double> times = new List<double>();
                if (forcedRounds >= 0) SetRounds((uint)forcedRounds);
                else
                {
                    SetRounds(8192);
                    for (int i = 0; i < 6; ++i) { double us = Profile(); if (i >= 3) times.Add(us); }
                    times.Sort();
                    SetRounds((uint)Math.Max(1, Math.Min(131072, 8192 * targetUs / Math.Max(1, times[1]))));
                }
                times.Clear();
                for (int i = 0; i < 5; ++i) times.Add(Profile());
                times.Sort(); CalibrationUs = times[2];
                if (CalibrationUs > 10000) throw new InvalidOperationException("Pulse exceeds 10 ms; refusing to start");
            }
            catch { Dispose(); throw; }
        }

        private void SetRounds(uint rounds)
        {
            Rounds = rounds;
            Check(UIntArg(kernel, 1, (UIntPtr)4, ref rounds), "bind rounds");
        }

        private double Profile()
        {
            IntPtr[] evt = new IntPtr[1];
            Check(clEnqueueNDRangeKernel(queue, kernel, 1, IntPtr.Zero, shape, shape, 0, IntPtr.Zero, evt), "profile enqueue");
            try
            {
                Check(clFinish(queue), "profile finish");
                ulong begin, end;
                Check(clGetEventProfilingInfo(evt[0], 0x1282, (UIntPtr)8, out begin, IntPtr.Zero), "profile start");
                Check(clGetEventProfilingInfo(evt[0], 0x1283, (UIntPtr)8, out end, IntPtr.Zero), "profile end");
                return (end - begin) / 1000.0;
            }
            finally { clReleaseEvent(evt[0]); }
        }

        public void Start()
        {
            thread = new Thread(delegate()
            {
                try
                {
                    long previous = 0;
                    while (!stopping)
                    {
                        if (paused) { previous = 0; stopEvent.WaitOne(20); continue; }
                        long now = Stopwatch.GetTimestamp();
                        if (previous != 0) { IntervalTicks += now - previous; ++IntervalCount; }
                        previous = now;
                        // At most one tiny job in flight per GPU. No unbounded queue, busy polling,
                        // runtime profiling, readback, or large/global-memory workload.
                        Check(clEnqueueNDRangeKernel(queue, kernel, 1, IntPtr.Zero, shape, shape, 0, IntPtr.Zero, null), "pulse enqueue");
                        Check(clFinish(queue), "pulse finish");
                        Interlocked.Increment(ref Jobs);
                        if (sleepMs > 0) stopEvent.WaitOne(sleepMs);
                    }
                }
                catch (Exception error) { Error = error; Stop(); }
            });
            thread.Name = "gpu-keepalive-" + Device.Index;
            thread.IsBackground = true;
            thread.Start();
        }

        public void Dispose()
        {
            if (thread != null && thread.IsAlive) thread.Join();
            if (queue != IntPtr.Zero) clFinish(queue);
            if (buffer != IntPtr.Zero) { clReleaseMemObject(buffer); buffer = IntPtr.Zero; }
            if (kernel != IntPtr.Zero) { clReleaseKernel(kernel); kernel = IntPtr.Zero; }
            if (program != IntPtr.Zero) { clReleaseProgram(program); program = IntPtr.Zero; }
            if (queue != IntPtr.Zero) { clReleaseCommandQueue(queue); queue = IntPtr.Zero; }
            if (context != IntPtr.Zero) { clReleaseContext(context); context = IntPtr.Zero; }
        }
    }

    private static void Stop() { stopping = true; stopEvent.Set(); }

    private static int Main(string[] args)
    {
        List<Worker> workers = new List<Worker>();
        try
        {
            double pulse = 10, seconds = 0; int interval = 2, threads = 64, forcedRounds = -1;
            bool list = false, startPaused = false;
            string ids = null, control = null;
            for (int i = 0; i < args.Length; ++i)
            {
                string arg = args[i];
                if (arg == "--help" || arg == "-h")
                {
                    Console.WriteLine("MoE4All GPU Keepalive (experimental, Windows x64)\n" +
                        "--list                 List OpenCL GPUs (indices differ from Vulkan).\n" +
                        "--devices 0,1          Select GPU indices; default: RX 7900 XTX only.\n" +
                        "--pulse-us 10          Startup GPU pulse target, 1..1000 us.\n" +
                        "--threads 64           Threads in the single workgroup, 1..64.\n" +
                        "--iterations N         Optional exact integer loop count, 0..131072.\n" +
                        "--interval-ms 2        Sleep after each pulse, 0..1000 ms; 0 submits continuously.\n" +
                        "--seconds 0            Run until stopped; positive values set a duration.\n" +
                        "--start-paused         Prepare without sending ongoing pulses.\n" +
                        "--control-file PATH    Optional local file: on, off, or stop.\n" +
                        "P: pause/resume; Q/Esc/Ctrl+C: stop. No driver settings are changed.\n" +
                        "Requires the GPU driver's OpenCL runtime; downloads nothing.");
                    return 0;
                }
                if (arg == "--list") { list = true; continue; }
                if (arg == "--start-paused") { startPaused = true; continue; }
                if (++i >= args.Length) throw new ArgumentException("Missing value for " + arg);
                string value = args[i];
                if (arg == "--devices") ids = value;
                else if (arg == "--pulse-us") pulse = Double.Parse(value, System.Globalization.CultureInfo.InvariantCulture);
                else if (arg == "--interval-ms") interval = Int32.Parse(value);
                else if (arg == "--threads") threads = Int32.Parse(value);
                else if (arg == "--iterations") forcedRounds = Int32.Parse(value);
                else if (arg == "--seconds") seconds = Double.Parse(value, System.Globalization.CultureInfo.InvariantCulture);
                else if (arg == "--control-file") control = System.IO.Path.GetFullPath(value);
                else throw new ArgumentException("Unknown option: " + arg);
            }
            if (Double.IsNaN(pulse) || pulse < 1 || pulse > 1000 || interval < 0 || interval > 1000 || Double.IsNaN(seconds) || seconds < 0 || Double.IsInfinity(seconds))
                throw new ArgumentException("Pulse, interval, or duration is out of range");
            if (threads < 1 || threads > 64 || forcedRounds < -1 || forcedRounds > 131072)
                throw new ArgumentException("Thread count or iteration count is out of range");
            List<Device> devices = Enumerate();
            foreach (Device device in devices) Console.WriteLine(device);
            if (list) return 0;
            HashSet<int> selected = new HashSet<int>();
            if (ids != null) foreach (string id in ids.Split(',')) selected.Add(Int32.Parse(id));
            foreach (int id in selected) if (id < 0 || id >= devices.Count) throw new ArgumentException("Invalid GPU index " + id);
            paused = startPaused;
            Console.CancelKeyPress += delegate(object sender, ConsoleCancelEventArgs evt) { evt.Cancel = true; Stop(); };
            foreach (Device device in devices)
            {
                if (ids == null ? !device.IsXtx : !selected.Contains(device.Index)) continue;
                Worker worker = new Worker(device, pulse, interval, threads, forcedRounds); workers.Add(worker);
                Console.WriteLine("GPU " + device.Index + ": one workgroup / " + threads + " threads / " + worker.Rounds +
                    " iterations / startup " + worker.CalibrationUs.ToString("F2") + " us / sleep " + interval + " ms");
            }
            if (workers.Count == 0) throw new InvalidOperationException("No selected RX 7900 XTX found; use --list and --devices explicitly");
            foreach (Worker worker in workers) worker.Start();
            Console.WriteLine("READY " + (paused ? "paused" : "running") + "; P pause/resume, Q/Esc/Ctrl+C stop. Driver settings unchanged.");
            Stopwatch timer = Stopwatch.StartNew();
            string lastControl = null;
            while (!stopping && (seconds == 0 || timer.Elapsed.TotalSeconds < seconds))
            {
                if (!Console.IsInputRedirected && Console.KeyAvailable)
                {
                    ConsoleKey key = Console.ReadKey(true).Key;
                    if (key == ConsoleKey.Q || key == ConsoleKey.Escape) Stop();
                    if (key == ConsoleKey.P) { paused = !paused; Console.WriteLine(paused ? "PAUSED" : "RUNNING"); }
                }
                if (control != null && System.IO.File.Exists(control))
                {
                    string value;
                    try { value = System.IO.File.ReadAllText(control).Trim().ToLowerInvariant(); }
                    catch (System.IO.IOException) { value = lastControl; }
                    if (value != lastControl)
                    {
                        if (value == "on") paused = false;
                        else if (value == "off") paused = true;
                        else if (value == "stop") Stop();
                        else throw new ArgumentException("Control file accepts only on, off, stop");
                        lastControl = value;
                        Console.WriteLine("CONTROL " + value);
                    }
                }
                stopEvent.WaitOne(100);
            }
            Stop();
            foreach (Worker worker in workers)
            {
                worker.Dispose();
                Console.WriteLine("STOPPED GPU " + worker.Device.Index + ": " + worker.Jobs + " pulses");
                if (worker.IntervalCount > 0)
                    Console.WriteLine("CADENCE GPU " + worker.Device.Index + ": " +
                        (1000.0 * worker.IntervalTicks / Stopwatch.Frequency / worker.IntervalCount).ToString("F3") + " ms mean start-to-start");
                if (worker.Error != null) throw worker.Error;
            }
            return 0;
        }
        catch (DllNotFoundException error)
        {
            Console.Error.WriteLine("GPU driver OpenCL runtime unavailable: " + error.Message); return 1;
        }
        catch (Exception error) { Console.Error.WriteLine("Keepalive: " + error.Message); return 1; }
        finally { Stop(); foreach (Worker worker in workers) worker.Dispose(); }
    }
}
