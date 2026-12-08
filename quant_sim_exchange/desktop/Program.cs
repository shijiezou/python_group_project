using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

internal static class Program
{
    [STAThread]
    public static int Main(string[] args)
    {
        string smokeFile = args.Length == 2 && args[0] == "--self-test" ? args[1] : null;
        string defaultData = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "SIMEX", "data");
        string overrideData = Environment.GetEnvironmentVariable("SIMEX_DATA_DIR");
        string data = Path.GetFullPath(String.IsNullOrWhiteSpace(overrideData) ? defaultData : overrideData);
        string mutexKey;
        using (var hash = SHA256.Create())
            mutexKey = Convert.ToBase64String(hash.ComputeHash(Encoding.UTF8.GetBytes(data.ToUpperInvariant())))
                .Replace('/', '_');

        bool exclusive;
        using (var mutex = new Mutex(true, @"Local\SIMEX-" + mutexKey, out exclusive))
        {
            if (!exclusive)
            {
                ReportFailure(smokeFile, "此数据目录已经有一个 SIMEX 窗口在运行。");
                return 1;
            }

            try
            {
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                using (var window = new ExchangeWindow(data, smokeFile))
                {
                    Application.Run(window);
                    return window.ExitCode;
                }
            }
            catch (Exception error)
            {
                ReportFailure(smokeFile, error.Message);
                return 1;
            }
        }
    }

    internal static void ReportFailure(string smokeFile, string message)
    {
        if (smokeFile != null)
            File.WriteAllText(smokeFile, "ERROR " + message, Encoding.UTF8);
        else
            MessageBox.Show(message, "SIMEX 启动失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
    }
}

internal sealed class ExchangeWindow : Form
{
    private readonly string data;
    private readonly string smokeFile;
    private readonly WebView2 web = new WebView2 { Dock = DockStyle.Fill, Visible = false };
    private readonly Label status = new Label {
        Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleCenter,
        Text = "正在启动 SIMEX，首次运行可能需要片刻…", ForeColor = Color.White, BackColor = Color.FromArgb(17, 17, 18),
    };
    private Process backend;
    private string startupError;
    private bool closing;
    public int ExitCode { get; private set; }

    internal ExchangeWindow(string data, string smokeFile)
    {
        this.data = data;
        this.smokeFile = smokeFile;
        Text = "SIMEX 模拟证券交易所";
        MinimumSize = new Size(940, 640);
        WindowState = FormWindowState.Maximized;
        if (smokeFile != null)
        {
            ShowInTaskbar = false;
            Opacity = 0;
        }
        Controls.Add(web);
        Controls.Add(status);
        Shown += HandleShown;
    }

    private async void HandleShown(object sender, EventArgs e)
    {
        try
        {
            string profile = Path.Combine(Path.GetDirectoryName(data), "webview");
            var environment = await CoreWebView2Environment.CreateAsync(userDataFolder: profile);
            await web.EnsureCoreWebView2Async(environment);
            if (closing) return;

            Uri address = await StartBackendAsync();
            if (closing) return;
            web.CoreWebView2.NavigationStarting += (view, args) => {
                Uri target;
                if (Uri.TryCreate(args.Uri, UriKind.Absolute, out target) && target.Scheme == address.Scheme
                    && target.Host == address.Host && target.Port == address.Port)
                    return;
                args.Cancel = true;
            };
            web.CoreWebView2.NewWindowRequested += (view, args) => {
                args.Handled = true;
                Uri target;
                if (Uri.TryCreate(args.Uri, UriKind.Absolute, out target)
                    && (target.Scheme == "https" || target.Scheme == "http"))
                    Process.Start(new ProcessStartInfo(target.AbsoluteUri) { UseShellExecute = true });
            };
            web.CoreWebView2.NavigationCompleted += (view, args) => {
                if (!args.IsSuccess)
                {
                    Fail("无法加载 SIMEX 界面（" + args.WebErrorStatus + "）。");
                    return;
                }
                web.Visible = true;
                status.Visible = false;
                if (smokeFile != null)
                {
                    File.WriteAllText(smokeFile, "OK " + web.CoreWebView2.DocumentTitle, Encoding.UTF8);
                    Close();
                }
            };
            web.Source = address;
        }
        catch (WebView2RuntimeNotFoundException)
        {
            if (!closing)
                Fail("需要 Microsoft Edge WebView2 Runtime。请使用 SIMEX 安装程序安装所需组件。");
        }
        catch (Exception error)
        {
            if (!closing)
                Fail(error.Message + "\n\n日志位置：" + Path.Combine(Path.GetDirectoryName(data), "simex.log"));
        }
    }

    private async Task<Uri> StartBackendAsync()
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string script = Path.Combine(root, "app", "desktop", "backend.py");
        var start = new ProcessStartInfo(Path.Combine(root, "runtime", "python.exe"), "-B \"" + script + "\"") {
            UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = Path.Combine(root, "app"),
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
        };
        start.EnvironmentVariables["SIMEX_DATA_DIR"] = data;
        backend = new Process { StartInfo = start };
        backend.ErrorDataReceived += (sender, args) => {
            if (!String.IsNullOrWhiteSpace(args.Data)) startupError = args.Data;
        };
        backend.Start();
        backend.BeginErrorReadLine();
        var ready = new TaskCompletionSource<Uri>();
        Task reader = ReadBackendAsync(backend, ready);
        if (await Task.WhenAny(ready.Task, reader, Task.Delay(120000)) != ready.Task && !ready.Task.IsCompleted)
            throw new IOException("等待本地撮合服务启动超时。");
        return await ready.Task;
    }

    private async Task ReadBackendAsync(Process process, TaskCompletionSource<Uri> ready)
    {
        try
        {
            var reader = process.StandardOutput;
            string line;
            while ((line = await reader.ReadLineAsync().ConfigureAwait(false)) != null)
            {
                const string prefix = "SIMEX_READY ";
                Uri address;
                if (line.StartsWith(prefix, StringComparison.Ordinal)
                    && Uri.TryCreate(line.Substring(prefix.Length), UriKind.Absolute, out address)
                    && address.Scheme == "http" && address.Host == "127.0.0.1")
                    ready.TrySetResult(address);
            }
            ready.TrySetException(new IOException("本地撮合服务已退出。" + (startupError ?? "")));
        }
        catch (Exception error)
        {
            ready.TrySetException(error);
        }
    }

    private void Fail(string message)
    {
        ExitCode = 1;
        Program.ReportFailure(smokeFile, message);
        Close();
    }

    protected override void OnFormClosed(FormClosedEventArgs e)
    {
        closing = true;
        try
        {
            if (backend != null && !backend.HasExited)
            {
                // EOF asks the private backend to stop serving and close its own workers.
                backend.StandardInput.Close();
                if (!backend.WaitForExit(7000))
                {
                    backend.Kill();
                    backend.WaitForExit(2000);
                }
            }
        }
        catch (InvalidOperationException)
        {
            // The child may exit between the status check and shutdown.
        }
        finally
        {
            if (backend != null) backend.Dispose();
            base.OnFormClosed(e);
        }
    }
}
