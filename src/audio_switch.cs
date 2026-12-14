using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

public static class Program {
    [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
    private class MMDeviceEnumerator {}

    [Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IMMDeviceEnumerator {
        int EnumAudioEndpoints(int dataFlow, int dwStateMask, out IMMDeviceCollection ppDevices);
        int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice ppEndpoint);
    }

    [Guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IMMDeviceCollection {
        int GetCount(out uint pcDevices);
        int Item(uint nDevice, out IMMDevice ppDevice);
    }

    [Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IMMDevice {
        int Activate(ref Guid iid, int dwClsCtx, IntPtr pActivationParams, [MarshalAs(UnmanagedType.IUnknown)] out object ppInterface);
        int OpenPropertyStore(int stgmAccess, out IPropertyStore ppProperties);
        int GetId([MarshalAs(UnmanagedType.LPWStr)] out string ppstrId);
    }

    [Guid("886d8eeb-8cf2-4446-8d02-cdba1dbdcf99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IPropertyStore {
        int GetCount(out uint cProps);
        int GetAt(uint iProp, out PropertyKey pkey);
        int GetValue(ref PropertyKey key, out PropVariant pv);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PropertyKey { public Guid fmtid; public uint pid; }

    [StructLayout(LayoutKind.Explicit)]
    private struct PropVariant {
        [FieldOffset(0)] public ushort vt;
        [FieldOffset(8)] public IntPtr pwszVal;
    }

    [ComImport, Guid("870af99c-171d-4f9e-af0d-e63df40c2bc9")]
    private class PolicyConfigClient {}

    [Guid("f8679f50-850a-41cf-9c72-430f290290c8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IPolicyConfig {
        int GetMixFormat(string pszDeviceName, IntPtr ppFormat);
        int GetDeviceFormat(string pszDeviceName, int bDefault, IntPtr ppFormat);
        int ResetDeviceFormat(string pszDeviceName);
        int SetDeviceFormat(string pszDeviceName, IntPtr pEndpointFormat, IntPtr mixFormat);
        int GetProcessingPeriod(string pszDeviceName, int bDefault, IntPtr pmftDefaultPeriod, IntPtr pmftMinimumPeriod);
        int SetProcessingPeriod(string pszDeviceName, IntPtr pmftPeriod);
        int GetShareMode(string pszDeviceName, IntPtr pMode);
        int SetShareMode(string pszDeviceName, IntPtr mode);
        int GetPropertyValue(string pszDeviceName, int bFxStore, IntPtr key, IntPtr pv);
        int SetPropertyValue(string pszDeviceName, int bFxStore, IntPtr key, IntPtr pv);
        int SetDefaultEndpoint([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, int role);
        int SetEndpointVisibility(string pszDeviceName, int bVisible);
    }

    private static string GetName(IMMDevice dev) {
        IPropertyStore store;
        dev.OpenPropertyStore(0, out store);
        var key = new PropertyKey { fmtid = new Guid("a45c254e-df1c-4efd-8020-67d146a850e0"), pid = 14 };
        PropVariant pv;
        store.GetValue(ref key, out pv);
        return pv.pwszVal != IntPtr.Zero ? Marshal.PtrToStringUni(pv.pwszVal) : "";
    }

    private static bool IsVirtual(string name) {
        string u = (name ?? "").ToUpperInvariant();
        return u.Contains("CABLE") || u.Contains("VB-AUDIO") || u.Contains("VOICEMEETER");
    }

    private static List<Tuple<string, string>> ListDevices(int dataFlow) {
        var list = new List<Tuple<string, string>>();
        var e = (IMMDeviceEnumerator)(new MMDeviceEnumerator());
        IMMDeviceCollection col;
        e.EnumAudioEndpoints(dataFlow, 1, out col);
        uint n;
        col.GetCount(out n);
        for (uint i = 0; i < n; i++) {
            IMMDevice d;
            col.Item(i, out d);
            string id;
            d.GetId(out id);
            list.Add(Tuple.Create(id, GetName(d)));
        }
        return list;
    }

    private static Tuple<string, string> GetDefault(int dataFlow) {
        var e = (IMMDeviceEnumerator)(new MMDeviceEnumerator());
        IMMDevice d;
        e.GetDefaultAudioEndpoint(dataFlow, 2, out d);
        string id;
        d.GetId(out id);
        return Tuple.Create(id, GetName(d));
    }

    private static void SetDefaultAllRoles(string id) {
        var pc = (IPolicyConfig)(new PolicyConfigClient());
        pc.SetDefaultEndpoint(id, 0);
        pc.SetDefaultEndpoint(id, 1);
        pc.SetDefaultEndpoint(id, 2);
    }

    public static int Main(string[] args) {
        if (args.Length == 0) return 1;
        string cmd = args[0];
        if (cmd == "get-default-mic") {
            var d = GetDefault(1);
            Console.WriteLine(d.Item1 + "|" + d.Item2);
            return 0;
        }
        if (cmd == "get-default-speaker") {
            var d = GetDefault(0);
            Console.WriteLine(d.Item1 + "|" + d.Item2);
            return 0;
        }
        if (cmd == "set-cable-mic") {
            foreach (var d in ListDevices(1)) {
                if (d.Item2.ToUpperInvariant().Contains("CABLE OUTPUT")) {
                    SetDefaultAllRoles(d.Item1);
                    Console.WriteLine(d.Item1 + "|" + d.Item2);
                    return 0;
                }
            }
            return 2;
        }
        if (cmd == "restore-mic") {
            string prefId = args.Length > 1 ? args[1] : "";
            var devs = ListDevices(1);
            Tuple<string, string> chosen = null;
            if (!string.IsNullOrEmpty(prefId)) {
                foreach (var d in devs) {
                    if (d.Item1 == prefId && !IsVirtual(d.Item2)) { chosen = d; break; }
                }
            }
            if (chosen == null) {
                foreach (var d in devs) {
                    if (IsVirtual(d.Item2)) continue;
                    string u = d.Item2.ToUpperInvariant();
                    if (chosen == null || u.Contains("HEADSET") || u.Contains("HANDS-FREE") || u.Contains("EARPHONE") || u.Contains("MICROPHONE")) {
                        chosen = d;
                        if (u.Contains("HEADSET") || u.Contains("HANDS-FREE")) break;
                    }
                }
            }
            if (chosen != null) {
                SetDefaultAllRoles(chosen.Item1);
                Console.WriteLine(chosen.Item1 + "|" + chosen.Item2);
                return 0;
            }
            return 3;
        }
        if (cmd == "restore-speaker") {
            var devs = ListDevices(0);
            Tuple<string, string> chosen = null;
            foreach (var d in devs) {
                if (IsVirtual(d.Item2)) continue;
                string u = d.Item2.ToUpperInvariant();
                if (chosen == null || u.Contains("HEADPHONE") || u.Contains("SPEAKER") || u.Contains("REALTEK")) {
                    chosen = d;
                    if (u.Contains("HEADPHONE")) break;
                }
            }
            if (chosen != null) {
                SetDefaultAllRoles(chosen.Item1);
                Console.WriteLine(chosen.Item1 + "|" + chosen.Item2);
                return 0;
            }
            return 3;
        }
        return 1;
    }
}
