// Native single-file Windows Installer + App Launcher for ddvoicechanger.
// Embeds the complete app payload + VB-Cable driver in a compressed ZIP resource.
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Management;
using System.Net;
using System.Reflection;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

public static class InstallerLauncher
{
    private const string AppVersion = "1.1.0";
    private const string ResourceName = "ddvc_payload.zip";

    private static string DefaultInstallDir {
        get {
            return Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "ddvoicechanger"
            );
        }
    }

    [STAThread]
    public static void Main(string[] args)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);

        string argStr = string.Join(" ", args).ToLowerInvariant();
        if (argStr.Contains("--uninstall"))
        {
            RunUninstall(DefaultInstallDir);
            return;
        }

        bool forceInstall = argStr.Contains("--install") || argStr.Contains("--reinstall");
        string exeDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
        string installDir = DefaultInstallDir;
        string markerPath = Path.Combine(installDir, ".installed_version");

        // 1. If already installed on this PC and not forcing reinstall: auto-update payload if newer and launch!
        if (!forceInstall && File.Exists(markerPath) && IsRuntimeReady(installDir))
        {
            TryRefreshCodePayloadIfNewer(installDir);
            LaunchApp(installDir);
            return;
        }

        // 2. Otherwise show clean dark Windows Installer GUI (with instant Portable launch option if inside repo)
        Application.Run(new SetupForm(exeDir, installDir));
    }

    private static bool IsRuntimeReady(string dir)
    {
        return File.Exists(Path.Combine(dir, ".venv", "Scripts", "pythonw.exe"))
            && File.Exists(Path.Combine(dir, "src", "server.py"));
    }

    private static bool IsBackendAlive()
    {
        try
        {
            var req = (HttpWebRequest)WebRequest.Create("http://127.0.0.1:8765/api/state");
            req.Timeout = 450;
            using (var resp = (HttpWebResponse)req.GetResponse())
            {
                return resp.StatusCode == HttpStatusCode.OK;
            }
        }
        catch { return false; }
    }

    private static void OpenExistingWindow()
    {
        try
        {
            var req = (HttpWebRequest)WebRequest.Create("http://127.0.0.1:8765/api/open-window");
            req.Method = "POST";
            req.ContentLength = 2;
            using (var s = req.GetRequestStream()) s.Write(Encoding.UTF8.GetBytes("{}"), 0, 2);
            req.Timeout = 1000;
            using (req.GetResponse()) { }
        }
        catch { }
    }

    private static void LaunchApp(string dir)
    {
        if (IsBackendAlive())
        {
            OpenExistingWindow();
            return;
        }
        string pyw = Path.Combine(dir, ".venv", "Scripts", "pythonw.exe");
        if (!File.Exists(pyw))
        {
            MessageBox.Show("Python runtime not found in " + dir + ". Re-run installer with --install.", "ddvoicechanger", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }
        var psi = new ProcessStartInfo
        {
            FileName = pyw,
            Arguments = "-m src.server",
            WorkingDirectory = dir,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        Process.Start(psi);
    }

    private static void ExtractPayload(string destDir, bool overwriteAll)
    {
        Directory.CreateDirectory(destDir);
        Assembly asm = Assembly.GetExecutingAssembly();
        using (Stream stream = asm.GetManifestResourceStream(ResourceName))
        {
            if (stream == null) throw new InvalidOperationException("Embedded app payload missing from executable.");
            using (var archive = new ZipArchive(stream, ZipArchiveMode.Read))
            {
                foreach (ZipArchiveEntry entry in archive.Entries)
                {
                    if (string.IsNullOrEmpty(entry.Name)) continue;
                    string outPath = Path.GetFullPath(Path.Combine(destDir, entry.FullName.Replace('/', '\\')));
                    if (!outPath.StartsWith(Path.GetFullPath(destDir), StringComparison.OrdinalIgnoreCase)) continue;
                    Directory.CreateDirectory(Path.GetDirectoryName(outPath));
                    if (!overwriteAll && File.Exists(outPath)) continue;
                    entry.ExtractToFile(outPath, true);
                }
            }
        }
    }

    private static void TryRefreshCodePayloadIfNewer(string installDir)
    {
        string markerPath = Path.Combine(installDir, ".installed_version");
        string installedVer = File.Exists(markerPath) ? File.ReadAllText(markerPath).Trim() : "";
        DateTime exeTime = File.GetLastWriteTimeUtc(Assembly.GetExecutingAssembly().Location);
        DateTime markerTime = File.Exists(markerPath) ? File.GetLastWriteTimeUtc(markerPath) : DateTime.MinValue;
        if (installedVer == AppVersion && exeTime <= markerTime.AddSeconds(2)) return;
        try
        {
            ExtractPayload(installDir, true);
            File.WriteAllText(markerPath, AppVersion);
        }
        catch { }
    }

    private static void RunUninstall(string installDir)
    {
        var r = MessageBox.Show("Uninstall ddvoicechanger from " + installDir + "?\n(Saved voices inside voices/ will also be removed.)", "Uninstall ddvoicechanger", MessageBoxButtons.YesNo, MessageBoxIcon.Question);
        if (r != DialogResult.Yes) return;
        try
        {
            string sw = Path.Combine(installDir, "src", "bin", "AudioSwitch.exe");
            if (File.Exists(sw))
            {
                var p1 = Process.Start(new ProcessStartInfo { FileName = sw, Arguments = "restore-mic", CreateNoWindow = true, UseShellExecute = false });
                if (p1 != null) p1.WaitForExit(3000);
                var p2 = Process.Start(new ProcessStartInfo { FileName = sw, Arguments = "restore-speaker", CreateNoWindow = true, UseShellExecute = false });
                if (p2 != null) p2.WaitForExit(3000);
            }
            string desk = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "ddvoicechanger.lnk");
            if (File.Exists(desk)) File.Delete(desk);
            string sm = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "ddvoicechanger");
            if (Directory.Exists(sm)) Directory.Delete(sm, true);
            Registry.CurrentUser.DeleteSubKeyTree(@"Software\Microsoft\Windows\CurrentVersion\Uninstall\ddvoicechanger", false);
            Process.Start(new ProcessStartInfo
            {
                FileName = "cmd.exe",
                Arguments = "/c timeout /t 2 >nul & rmdir /s /q \"" + installDir + "\"",
                CreateNoWindow = true,
                UseShellExecute = false,
            });
            MessageBox.Show("ddvoicechanger has been uninstalled cleanly.", "ddvoicechanger", MessageBoxButtons.OK, MessageBoxIcon.Information);
        }
        catch (Exception ex)
        {
            MessageBox.Show("Uninstall notice: " + ex.Message, "ddvoicechanger", MessageBoxButtons.OK, MessageBoxIcon.Warning);
        }
    }

    private class SetupForm : Form
    {
        private readonly string _sourceDir;
        private TextBox _dirBox;
        private CheckBox _chkShortcuts;
        private CheckBox _chkCloner;
        private CheckBox _chkVbCable;
        private ProgressBar _bar;
        private Label _statusLbl;
        private TextBox _logBox;
        private Button _installBtn;
        private Button _portableBtn;
        private bool _installing;

        public SetupForm(string sourceDir, string defaultDir)
        {
            _sourceDir = sourceDir;
            Text = "ddvoicechanger v" + AppVersion + " — Windows Installer";
            Size = new Size(560, 455);
            StartPosition = FormStartPosition.CenterScreen;
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            BackColor = Color.FromArgb(10, 14, 23);
            ForeColor = Color.FromArgb(241, 245, 249);
            Font = new Font("Segoe UI", 9.5f);
            try { Icon = Icon.ExtractAssociatedIcon(Assembly.GetExecutingAssembly().Location); } catch { }

            var title = new Label
            {
                Text = "ddvoicechanger — Real-Time Voice Studio & Voice Cloner",
                Location = new Point(22, 18),
                Size = new Size(500, 26),
                Font = new Font("Segoe UI Semibold", 13f, FontStyle.Bold),
                ForeColor = Color.White,
            };
            var sub = new Label
            {
                Text = "Installs isolated Python 3.12 + DirectML / Intel Arc XPU runtime, CoreAudio switcher, & shortcuts.",
                Location = new Point(22, 46),
                Size = new Size(500, 22),
                ForeColor = Color.FromArgb(148, 163, 184),
                Font = new Font("Segoe UI", 8.8f),
            };

            var dirLbl = new Label { Text = "Install Location:", Location = new Point(22, 78), Size = new Size(120, 20), ForeColor = Color.FromArgb(203, 213, 225) };
            _dirBox = new TextBox
            {
                Text = defaultDir,
                Location = new Point(22, 100),
                Size = new Size(498, 26),
                BackColor = Color.FromArgb(17, 24, 39),
                ForeColor = Color.White,
                BorderStyle = BorderStyle.FixedSingle,
            };

            _chkShortcuts = new CheckBox
            {
                Text = "Create Desktop & Start Menu shortcuts (ddvoicechanger)",
                Checked = true,
                Location = new Point(22, 136),
                Size = new Size(490, 22),
                ForeColor = Color.FromArgb(226, 232, 240),
            };
            _chkCloner = new CheckBox
            {
                Text = "Include Zero-Shot Cloner, 2-Speaker Voice A/B Split & Hinglish TTS (~1.5 GB models)",
                Checked = true,
                Location = new Point(22, 162),
                Size = new Size(500, 22),
                ForeColor = Color.FromArgb(226, 232, 240),
            };
            _chkVbCable = new CheckBox
            {
                Text = "Install VB-Audio Virtual Cable driver (if missing on this PC)",
                Checked = true,
                Location = new Point(22, 188),
                Size = new Size(490, 22),
                ForeColor = Color.FromArgb(226, 232, 240),
            };

            _statusLbl = new Label
            {
                Text = IsRuntimeReady(_sourceDir)
                    ? "Local runtime & models detected alongside EXE — PC install takes only a few seconds."
                    : "Ready to install on this PC.",
                Location = new Point(22, 222),
                Size = new Size(498, 20),
                ForeColor = Color.FromArgb(134, 239, 172),
                Font = new Font("Segoe UI", 8.8f),
            };

            _bar = new ProgressBar { Location = new Point(22, 246), Size = new Size(498, 18), Style = ProgressBarStyle.Continuous };

            _logBox = new TextBox
            {
                Multiline = true,
                ReadOnly = true,
                ScrollBars = ScrollBars.Vertical,
                Location = new Point(22, 272),
                Size = new Size(498, 92),
                BackColor = Color.FromArgb(15, 23, 42),
                ForeColor = Color.FromArgb(203, 213, 225),
                Font = new Font("Consolas", 8.3f),
                BorderStyle = BorderStyle.FixedSingle,
            };

            _installBtn = new Button
            {
                Text = "Install to PC && Launch",
                Location = new Point(22, 374),
                Size = new Size(340, 36),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(37, 99, 235),
                ForeColor = Color.White,
                Font = new Font("Segoe UI Semibold", 10f, FontStyle.Bold),
                Cursor = Cursors.Hand,
            };
            _installBtn.FlatAppearance.BorderSize = 0;
            _installBtn.Click += (s, e) => StartInstall();

            _portableBtn = new Button
            {
                Text = "Run Portable",
                Location = new Point(372, 374),
                Size = new Size(148, 36),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(30, 41, 59),
                ForeColor = Color.FromArgb(226, 232, 240),
                Font = new Font("Segoe UI", 9.5f),
                Visible = IsRuntimeReady(_sourceDir),
                Cursor = Cursors.Hand,
            };
            _portableBtn.FlatAppearance.BorderSize = 0;
            _portableBtn.Click += (s, e) => { LaunchApp(_sourceDir); Close(); };

            Controls.AddRange(new Control[] { title, sub, dirLbl, _dirBox, _chkShortcuts, _chkCloner, _chkVbCable, _statusLbl, _bar, _logBox, _installBtn, _portableBtn });
        }

        private void Log(string line, int pct = -1)
        {
            if (InvokeRequired) { BeginInvoke((Action)(() => Log(line, pct))); return; }
            _statusLbl.Text = line;
            if (pct >= 0 && pct <= 100) _bar.Value = pct;
            _logBox.AppendText(line + Environment.NewLine);
        }

        private static string DetectGpuVendor()
        {
            try
            {
                using (var searcher = new ManagementObjectSearcher("SELECT Name FROM Win32_VideoController"))
                {
                    foreach (ManagementObject obj in searcher.Get())
                    {
                        string name = (obj["Name"] ?? "").ToString().ToUpperInvariant();
                        if (name.Contains("INTEL") && name.Contains("ARC")) return "xpu";
                        if (name.Contains("NVIDIA")) return "cuda";
                    }
                }
            }
            catch { }
            return "cpu";
        }

        private static bool HasVbCable()
        {
            try
            {
                using (var searcher = new ManagementObjectSearcher("SELECT Name FROM Win32_SoundDevice"))
                {
                    foreach (ManagementObject obj in searcher.Get())
                    {
                        string name = (obj["Name"] ?? "").ToString().ToUpperInvariant();
                        if (name.Contains("VB-AUDIO VIRTUAL CABLE")) return true;
                    }
                }
            }
            catch { }
            return false;
        }

        private static int RunCmd(string exe, string args, string workDir, Action<string> onOut)
        {
            var psi = new ProcessStartInfo
            {
                FileName = exe,
                Arguments = args,
                WorkingDirectory = workDir,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            psi.EnvironmentVariables["UV_LINK_MODE"] = "hardlink";
            using (var p = Process.Start(psi))
            {
                p.OutputDataReceived += (s, e) => { if (!string.IsNullOrWhiteSpace(e.Data)) onOut(e.Data); };
                p.ErrorDataReceived += (s, e) => { if (!string.IsNullOrWhiteSpace(e.Data)) onOut(e.Data); };
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
                p.WaitForExit();
                return p.ExitCode;
            }
        }

        private static void CopyDir(string src, string dst)
        {
            Directory.CreateDirectory(dst);
            foreach (string file in Directory.GetFiles(src))
            {
                string target = Path.Combine(dst, Path.GetFileName(file));
                if (!File.Exists(target)) File.Copy(file, target, false);
            }
            foreach (string dir in Directory.GetDirectories(src))
            {
                CopyDir(dir, Path.Combine(dst, Path.GetFileName(dir)));
            }
        }

        private void StartInstall()
        {
            if (_installing) return;
            _installing = true;
            _installBtn.Enabled = false;
            _portableBtn.Enabled = false;
            string targetDir = Path.GetFullPath(_dirBox.Text.Trim());
            bool doShortcuts = _chkShortcuts.Checked;
            bool doCloner = _chkCloner.Checked;
            bool doVb = _chkVbCable.Checked;

            var worker = new Thread(() =>
            {
                try
                {
                    Log("[1/6] Extracting ddvoicechanger application files to " + targetDir + "...", 10);
                    ExtractPayload(targetDir, true);

                    // Copy cached models if running from an existing workspace folder to save GBs of downloads
                    string srcModels = Path.Combine(_sourceDir, "models");
                    string dstModels = Path.Combine(targetDir, "models");
                    if (!string.Equals(_sourceDir, targetDir, StringComparison.OrdinalIgnoreCase) && Directory.Exists(srcModels))
                    {
                        Log("Copying local AI models from source folder...", 20);
                        CopyDir(srcModels, dstModels);
                        string srcCamp = Path.Combine(_sourceDir, "vendor", "seed_vc", "campplus_cn_common.bin");
                        string dstCamp = Path.Combine(targetDir, "vendor", "seed_vc", "campplus_cn_common.bin");
                        if (File.Exists(srcCamp) && !File.Exists(dstCamp))
                        {
                            Directory.CreateDirectory(Path.GetDirectoryName(dstCamp));
                            File.Copy(srcCamp, dstCamp, false);
                        }
                    }

                    Log("[2/6] Checking uv & Python 3.12 runtime...", 30);
                    string uvExe = ResolveUv();
                    if (string.IsNullOrEmpty(uvExe))
                    {
                        RunCmd("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -Command \"irm https://astral.sh/uv/install.ps1 | iex\"", targetDir, line => Log("  " + line));
                        uvExe = ResolveUv();
                    }
                    if (string.IsNullOrEmpty(uvExe)) throw new Exception("Failed to install uv package manager.");

                    string venvDir = Path.Combine(targetDir, ".venv");
                    string pyExe = Path.Combine(venvDir, "Scripts", "python.exe");
                    if (!File.Exists(pyExe))
                    {
                        RunCmd(uvExe, "python install 3.12", targetDir, line => Log("  " + line));
                        if (RunCmd(uvExe, "venv --python 3.12 .venv", targetDir, line => Log("  " + line)) != 0)
                            throw new Exception("Could not create Python 3.12 virtual environment.");
                    }

                    Log("[3/6] Installing core DirectML & audio dependencies...", 48);
                    if (RunCmd(uvExe, "pip install --python .venv\\Scripts\\python.exe -r requirements.txt", targetDir, line => Log("  " + line)) != 0)
                        throw new Exception("Failed installing core requirements.");

                    if (doCloner)
                    {
                        string gpu = DetectGpuVendor();
                        Log("[4/6] Installing GPU Cloner runtime (detected: " + gpu.ToUpperInvariant() + ")...", 62);
                        string extraIdx = "";
                        if (gpu == "xpu")
                        {
                            RunCmd(uvExe, "pip install --python .venv\\Scripts\\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/xpu", targetDir, line => Log("  " + line));
                            extraIdx = " --extra-index-url https://download.pytorch.org/whl/xpu --index-strategy unsafe-best-match";
                        }
                        else if (gpu == "cuda")
                        {
                            RunCmd(uvExe, "pip install --python .venv\\Scripts\\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu124", targetDir, line => Log("  " + line));
                            extraIdx = " --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match";
                        }
                        else
                        {
                            RunCmd(uvExe, "pip install --python .venv\\Scripts\\python.exe torch torchaudio", targetDir, line => Log("  " + line));
                        }
                        RunCmd(uvExe, "pip install --python .venv\\Scripts\\python.exe -r requirements-cloner.txt" + extraIdx, targetDir, line => Log("  " + line));
                    }

                    Log("[5/6] Verifying CoreAudio switcher & AI weights...", 78);
                    string swExe = Path.Combine(targetDir, "src", "bin", "AudioSwitch.exe");
                    string csc = @"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe";
                    if (!File.Exists(swExe) && File.Exists(csc))
                    {
                        Directory.CreateDirectory(Path.GetDirectoryName(swExe));
                        RunCmd(csc, "/nologo /optimize /out:\"src\\bin\\AudioSwitch.exe\" \"src\\audio_switch.cs\"", targetDir, line => Log("  " + line));
                    }
                    string clonerFlag = doCloner ? " --cloner" : "";
                    if (RunCmd(pyExe, "-m src.bootstrap_models --root \"" + targetDir + "\"" + clonerFlag, targetDir, line => Log("  " + line)) != 0)
                        Log("Warning: some optional models did not finish downloading; core voices still work.");

                    if (doVb && !HasVbCable())
                    {
                        string vbExe = Path.Combine(targetDir, "drivers", "vbcable", "VBCABLE_Setup_x64.exe");
                        if (File.Exists(vbExe))
                        {
                            Log("Launching VB-Audio Virtual Cable setup (approve prompt to install driver)...", 88);
                            try
                            {
                                var vp = Process.Start(new ProcessStartInfo { FileName = vbExe, Verb = "runas", UseShellExecute = true });
                                if (vp != null) vp.WaitForExit();
                            }
                            catch { }
                        }
                    }

                    Log("[6/6] Registering PC installation & Desktop/Start Menu shortcuts...", 94);
                    string installedExe = Path.Combine(targetDir, "ddvoicechanger.exe");
                    string selfExe = Assembly.GetExecutingAssembly().Location;
                    if (!string.Equals(Path.GetFullPath(selfExe), installedExe, StringComparison.OrdinalIgnoreCase))
                        File.Copy(selfExe, installedExe, true);

                    if (doShortcuts)
                    {
                        string deskLnk = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "ddvoicechanger.lnk");
                        string smDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "ddvoicechanger");
                        Directory.CreateDirectory(smDir);
                        string smLnk = Path.Combine(smDir, "ddvoicechanger.lnk");
                        CreateShortcut(deskLnk, installedExe, targetDir);
                        CreateShortcut(smLnk, installedExe, targetDir);
                    }

                    using (var key = Registry.CurrentUser.CreateSubKey(@"Software\Microsoft\Windows\CurrentVersion\Uninstall\ddvoicechanger"))
                    {
                        key.SetValue("DisplayName", "ddvoicechanger — Real-Time Voice Studio");
                        key.SetValue("DisplayVersion", AppVersion);
                        key.SetValue("Publisher", "ddvoicechanger");
                        key.SetValue("InstallLocation", targetDir);
                        key.SetValue("DisplayIcon", installedExe);
                        key.SetValue("UninstallString", "\"" + installedExe + "\" --uninstall");
                    }

                    File.WriteAllText(Path.Combine(targetDir, ".installed_version"), AppVersion);
                    Log("Install complete! Launching ddvoicechanger...", 100);
                    BeginInvoke((Action)(() =>
                    {
                        LaunchApp(targetDir);
                        Close();
                    }));
                }
                catch (Exception ex)
                {
                    Log("Install failed: " + ex.Message, 0);
                    BeginInvoke((Action)(() =>
                    {
                        MessageBox.Show(ex.Message, "ddvoicechanger Setup Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
                        _installBtn.Enabled = true;
                        _portableBtn.Enabled = IsRuntimeReady(_sourceDir);
                        _installing = false;
                    }));
                }
            });
            worker.IsBackground = true;
            worker.Start();
        }

        private static string ResolveUv()
        {
            string[] candidates = new[]
            {
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".local", "bin", "uv.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cargo", "bin", "uv.exe"),
            };
            foreach (var c in candidates) if (File.Exists(c)) return c;
            string pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
            foreach (var p in pathEnv.Split(';'))
            {
                if (string.IsNullOrWhiteSpace(p)) continue;
                try
                {
                    string f = Path.Combine(p.Trim(), "uv.exe");
                    if (File.Exists(f)) return f;
                }
                catch { }
            }
            return null;
        }

        private static void CreateShortcut(string lnkPath, string targetExe, string workDir)
        {
            string ps = "$s = (New-Object -ComObject WScript.Shell).CreateShortcut('" + lnkPath.Replace("'", "''") + "'); " +
                        "$s.TargetPath = '" + targetExe.Replace("'", "''") + "'; " +
                        "$s.WorkingDirectory = '" + workDir.Replace("'", "''") + "'; " +
                        "$s.IconLocation = '" + targetExe.Replace("'", "''") + ",0'; " +
                        "$s.Save()";
            RunCmd("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -Command \"" + ps + "\"", workDir, _ => { });
        }
    }
}
