import os, time, serial
def w(p, v):
    try:
        with open(os.path.join("/sys/class/pwm/pwmchip0", p), "w") as f: f.write(str(v))
    except: pass
for ch in [0, 1]:
    if not os.path.exists(f"/sys/class/pwm/pwmchip0/pwm{ch}"):
        try: w("export", ch)
        except: pass
    w(f"pwm{ch}/period", 20000000)
    w(f"pwm{ch}/enable", 1)
w("pwm0/duty_cycle", 1490000)
w("pwm1/duty_cycle", 1550000)
print("车应该开始动了！终端会打印串口数据。按 Ctrl+C 退出。")
try:
    ser = serial.Serial("/dev/ttyUSB0", 9600, timeout=0.1)
    while True:
        d = ser.read(ser.in_waiting or 1)
        if d: print(f"收到: {d.hex()}")
        else: print("串口无数据...")
        time.sleep(0.1)
except KeyboardInterrupt:
    pass
finally:
    w("pwm1/duty_cycle", 1510000)
    w("pwm0/duty_cycle", 1490000)
    print("\n已停止")
