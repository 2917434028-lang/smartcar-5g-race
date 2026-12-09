import time
import os
import sys

# 强制要求 sudo 权限，否则写 sysfs 可能失败
if os.geteuid() != 0:
    print("⚠️ 请使用 sudo 运行此脚本！例如: sudo python3 ~/5G/tools/test_pure_motor.py")
    # 尝试重新用 sudo 运行自己
    os.execvp("sudo", ["sudo", sys.executable] + sys.argv)

MOTOR_NEUTRAL = 1510000
PWM_CRUISE = 1550000
PWM_STOP = 1450000

def write_sysfs(ch, value):
    path = f"/sys/class/pwm/pwmchip0/pwm{ch}/duty_cycle"
    try:
        with open(path, "w") as f:
            f.write(str(value))
    except Exception as e:
        print(f"❌ 写入 {path} 失败: {e}")

def init_pwm():
    print("🔧 初始化 PWM...")
    for ch in [0, 1]:
        if not os.path.exists(f"/sys/class/pwm/pwmchip0/pwm{ch}"):
            try:
                with open("/sys/class/pwm/pwmchip0/export", "w") as f:
                    f.write(str(ch))
            except Exception: pass
            
        try:
            with open(f"/sys/class/pwm/pwmchip0/pwm{ch}/period", "w") as f:
                f.write("20000000")
            with open(f"/sys/class/pwm/pwmchip0/pwm{ch}/enable", "w") as f:
                f.write("0")
        except Exception: pass

    print("⏳ 发送中位信号，等待电调解锁 (3秒)...")
    for _ in range(30):
        write_sysfs(0, 1490000)
        write_sysfs(1, MOTOR_NEUTRAL)
        time.sleep(0.1)
        
    try:
        with open("/sys/class/pwm/pwmchip0/pwm0/enable", "w") as f: f.write("1")
        with open("/sys/class/pwm/pwmchip0/pwm1/enable", "w") as f: f.write("1")
    except Exception: pass
    
    print("✅ PWM 已开启！")

if __name__ == '__main__':
    init_pwm()
    
    print("\n👉 观察车轮：现在给前进指令 (1550000)，持续 3 秒...")
    write_sysfs(1, PWM_CRUISE)
    time.sleep(3)
    
    print("👉 现在刹车 (1450000)，持续 2 秒...")
    write_sysfs(1, PWM_STOP)
    time.sleep(2)
    
    print("🛑 停止，回到中位...")
    write_sysfs(1, MOTOR_NEUTRAL)
    time.sleep(1)
    
    # 关闭 PWM
    try:
        with open("/sys/class/pwm/pwmchip0/pwm1/enable", "w") as f: f.write("0")
        with open("/sys/class/pwm/pwmchip0/pwm0/enable", "w") as f: f.write("0")
    except Exception: pass
    
    print("✅ 测试完成！")
