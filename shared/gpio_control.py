import logging
import subprocess
import time

logger = logging.getLogger("gpio_control")


class FieldGPIOController:
    def __init__(self, led_pin: int = 17, button_pin: int = 27):
        self.is_shutting_down = False
        self.enabled = False
        try:
            from gpiozero import Button, LED
            self.led = LED(led_pin)
            self.button = Button(button_pin, pull_up=True, bounce_time=0.05, hold_time=2.0)
            self.button.when_held = self._handle_shutdown
            self.enabled = True
        except Exception:
            logger.info("GPIO-pinnejä ei havaittu (PC-tila) – ohjataan tapahtumat lokiin.")

    def signal_ready(self) -> None:
        if self.enabled and not self.is_shutting_down:
            self.led.blink(on_time=0.4, off_time=0.2, n=2, background=True)
        else:
            logger.info("[GPIO] Tila-LED: Laite valmis (2x välähdys)")

    def signal_detection(self) -> None:
        if self.enabled and not self.is_shutting_down:
            self.led.blink(on_time=0.1, off_time=0.1, n=3, background=True)
        else:
            logger.info("[GPIO] Tila-LED: Lintu tunnistettu! (3x välähdys)")

    def _handle_shutdown(self) -> None:
        if self.is_shutting_down or not self.enabled:
            return
        self.is_shutting_down = True
        self.led.blink(on_time=0.06, off_time=0.06, n=10, background=False)
        self.led.on()
        time.sleep(0.5)
        subprocess.run(["sudo", "/sbin/shutdown", "-h", "now"], check=False)

    def cleanup(self) -> None:
        if self.enabled:
            self.led.off()
            self.led.close()
            self.button.close()
