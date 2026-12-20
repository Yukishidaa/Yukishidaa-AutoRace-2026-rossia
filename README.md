# AutoRace 2026 · U-Net v2 и Nav2 MPPI

[Объезд блока](gifs/block-comparison.gif) · [Прогресс PPO](gifs/block-progress.gif) · [Шпильки и S-повороты](gifs/hairpins-s-100.gif) · [Все GIF](gifs/) · [100 кругов без препятствий](gifs/laps-100.gif)

[Интерактивный 2D-симулятор Gymnasium без ROS и Gazebo](robot_bringup/rl/2D.md) уже доступен для демонстрации. Первый пилот PPO на прямой завершён. [Движение](gifs/driving.gif) · [Прогресс](gifs/progress.gif)

В ветке `codex/rl-navigation` подготовлена [среда Gymnasium с визуальной панелью](robot_bringup/rl/README.md). [Видео поворота](robot_bringup/rl/examples/turn.mp4) · [Остановка перед блоками](robot_bringup/rl/examples/blocked.mp4) · [План RL](RL_PLAN.md). В демонстрациях используется тестовый сценарий, обучение в Gazebo ещё не запускалось.

Базовая версия из `codex/neural-navigation` для ROS 2 Lyrical и Gazebo Jetty. Робот строит локальную карту по передней камере и одометрии, использует лидар для объезда и торможения, ждёт зелёного, останавливается у закрытого шлагбаума и за финишем. Геометрия мира доступна только стенду испытаний. Парковка и отдельная зона обязательного торможения ещё требуют реализации. Проверки на Orange Pi и физическом роботе впереди.

[Задачи команды](TEAM_TASKS.md) · [Устройство системы](ARCHITECTURE.md) · [Параметры контроллера](robocar_controller/README.md) · [Журнал заездов](EXPERIMENTS.md) · [План](ROADMAP.md)

### Измерения в Gazebo

В двух полных заездах `fast` прошёл штатную сцену за 123,56 с и зеркальную за 123,12 с. У `flow` контрольный круг занял 147,85 с. Профиль `fast` сильнее меняет скорость. На произвольных расстановках он пока не проверен. [Сравнение скорости](mvp/series/146/speed.png) · [штатный круг](mvp/series/146/lap.png) · [зеркальный круг](mvp/series/148/lap.png).

## Установка на другом компьютере

На компьютере должны быть заранее установлены ROS 2 Lyrical, совместимый Gazebo Jetty с ROS-интеграцией, RViz, `rosdep`, `colcon`, Python и `python3-venv`. Нужны графический рабочий стол и доступ к GitHub; при закрытом репозитории сначала настройте доступ команды. Официальные инструкции: [ROS 2 Lyrical](https://docs.ros.org/en/lyrical/Installation.html), [интеграция ROS и Gazebo](https://gazebosim.org/docs/jetty/ros_installation/). Инициализируйте `rosdep`, если это ещё не сделано в системе.

Клонируйте репозиторий **непосредственно в корень отдельного workspace**: `run_unet_mppi.sh` ожидает `install/` рядом со скриптом. Веса v2 находятся в репозитории, отдельное обучение не требуется.

```bash
git clone --branch codex/rl-navigation https://github.com/Yukishidaa/Yukishidaa-AutoRace-2026-rossia.git autorace-neural
cd autorace-neural
source /opt/ros/lyrical/setup.bash
sudo apt update
sudo apt install ros-lyrical-nav2-controller ros-lyrical-nav2-mppi-controller ros-lyrical-nav2-lifecycle-manager
rosdep update
rosdep install --from-paths robot_description robot_bringup referee_console robocar_controller --ignore-src -r -y
colcon build
source install/setup.bash
```

Создайте окружение модели, используя системный Python той же версии, что и у установленного ROS. Доступ к системным пакетам нужен для `rclpy`, OpenCV и остальных зависимостей ROS. Ниже установлена CPU-версия PyTorch. Скачивание требует интернета и свободного места.

```bash
mkdir -p recordings
python3 -m venv --system-site-packages recordings/.unet-env
recordings/.unet-env/bin/python -m pip install 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cpu
recordings/.unet-env/bin/python -c 'import torch, cv2, numpy, rclpy; print("torch:", torch.__version__)'
```

Если `venv` или `pip` отсутствуют, установите соответствующие системные пакеты Python и повторите шаг. Если импорт `rclpy` не работает, проверьте, что в этом терминале подключены ROS и `install/setup.bash` и что версия Python совпадает с версией ROS. Набор команд описывает текущую конфигурацию проекта; на чистом компьютере он пока отдельно не проверялся.

Если `ros2 pkg prefix nav2_mppi_controller` не находит пакет, проверьте установку Nav2. Для ноутбука с локальной распаковкой см. [настройку окружения](robocar_controller/README.md).

## Полный заезд в Gazebo

Выполняйте команды из корня проекта. Во всех терминалах подключите одно и то же окружение.

```bash
source /opt/ros/lyrical/setup.bash
source install/local_setup.bash
```

**Терминал 1.** Дождитесь появления робота на стартовой прямой.

```bash
ros2 launch robot_bringup autorace_2026.launch.py rviz:=false reduce_clock:=true
```

**Терминал 2.** По умолчанию запускается `local_road` с профилем **fast** (до 22 см/с), автоматическим шлагбаумом и остановкой за финишем.

```bash
./run_unet_mppi.sh
```

Для резервного профиля **flow** (до 16 см/с) используйте вместо этой команды `./run_unet_mppi.sh local_road flow`. Обе миссии останутся включёнными.

**Терминал 3.** После активации контроллера и сообщения `Reference: unet_local` переключите светофор. Вторую команду выполните отдельно, когда робот остановится у закрытого шлагбаума. Это действия судьи в симуляторе.

```bash
ros2 run referee_console sim_track_control light green
```

```bash
ros2 run referee_console sim_track_control gate open
```

**Окно локальной карты** можно открыть в четвёртом терминале.

```bash
python3 robot_bringup/scripts/road_view.py
```

[Пример записи карты](mvp/series/142/road_view.mp4). Для аварийной остановки с фиксацией используйте команду ниже. Перед новым заездом завершите процессы через Ctrl+C и запустите новый мир. Не запускайте несколько контроллеров одновременно.

```bash
ros2 service call /mppi_guard/emergency_stop std_srvs/srv/SetBool '{data: true}'
```

## Другие режимы

| Команда | Назначение |
|---|---|
| `./run_autorace.sh` | Симулятор и эталонный Pure Pursuit без U-Net. Опция `--record` включает rosbag. |
| `./run_unet.sh` | Ранний MVP следования по разметке с U-Net, запускает собственную симуляцию |
| `./control_track.sh` | Интерактивный пульт судьи в другом терминале |
| `./run_unet_mppi.sh unet baseline` | Ранний режим `unet` в уже запущенном мире, без автоматического шлагбаума и финиша |

## Симулятор трассы

Основа проекта — ROS 2 Lyrical и Gazebo Jetty. В симуляторе собраны модель дифференциального `robocar` (`279 × 220,5 мм`, колёса `Ø85 мм`, колея `193,8 мм`) и трасса `5,20 × 4,70 м` с неровностями, зигзагом, стройкой, парковкой и шлагбаумом.

![Трасса AutoRace 2026](AutoRace2026.webp)

## Состав пакетов

- `robot_description` — Xacro/URDF дифференциального `robocar` (`urdf/robocar.urdf.xacro`, `config/robocar_params.yaml`) с моделью камеры, RPLIDAR C1 (на высоте `156 мм`), IMU и дифференциального привода.
- `robot_bringup` — мир Gazebo `autorace_2026.sdf`, меши трассы и неровностей `620 × 75 × 12,5 мм`, конфигурация `ros_gz_bridge`, launch `autorace_2026.launch.py` и профиль RViz2.
- `referee_console` — адаптер `/cmd_vel` (`TwistStamped` → `Twist` с watchdog `0,35 с`) и пульт трассы `sim_track_control` (светофор, шлагбаум, случайная расстановка блоков и парковки).
- `robocar_controller` — локальная дорога, MPPI, Pure Pursuit, миссии и независимая проверка тормозного пути.

## Запуск в Docker (ROS 2 Lyrical + NVIDIA GPU)

Дополнительный запуск симулятора с заранее подготовленным образом `ros-course:lyrical-nvidia`. Образ не входит в репозиторий. Для проверки U-Net и MPPI используйте основной запуск выше.

```bash
AUTH_DIR=$(mktemp -d /tmp/autorace-xauth.XXXXXX)
touch "$AUTH_DIR/Xauthority" && chmod 600 "$AUTH_DIR/Xauthority"
xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$AUTH_DIR/Xauthority" nmerge -
docker run -it --rm --init --name autorace-sim --gpus all --shm-size 1g \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e GZ_IP=127.0.0.1 \
  -e DISPLAY -e XAUTHORITY=/tmp/ros.xauth \
  -e QT_ENABLE_HIGHDPI_SCALING=0 \
  -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
  -v "$AUTH_DIR/Xauthority:/tmp/ros.xauth:ro" \
  -v "$PWD:/ws/src/my_robot:ro" -w /ws \
  ros-course:lyrical-nvidia bash -lc '
    . /opt/ros/lyrical/setup.sh && \
    colcon build --symlink-install && \
    . install/setup.bash && \
    ros2 launch robot_bringup autorace_2026.launch.py
  '
rm -rf "$AUTH_DIR"
```

Headless-запуск без дисплея и окон (например, для автоматических прогонов или записи топиков):

```bash
docker run -it --rm --init --name autorace-sim --gpus all --network none --shm-size 1g \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e GZ_IP=127.0.0.1 \
  -v "$PWD:/ws/src/my_robot:ro" -w /ws \
  ros-course:lyrical-nvidia bash -lc '
    . /opt/ros/lyrical/setup.sh && \
    colcon build --symlink-install && \
    . install/setup.bash && \
    ros2 launch robot_bringup autorace_2026.launch.py \
      rviz:=false gz_args:="-r -s --headless-rendering autorace_2026.sdf"
  '
```

Подключиться к запущенному контейнеру из второго терминала (для запуска вашей ноды или `sim_track_control`):

```bash
docker exec -it autorace-sim bash -lc '. /opt/ros/lyrical/setup.sh && . /ws/install/setup.bash && exec bash'
```

## Публичные топики ROS 2

| Топик | Тип | Назначение |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/msg/TwistStamped` | Вход команд управления (до 0,40 м/с и 1,25 рад/с по модулю) |
| `/unet/classes` | `sensor_msgs/msg/Image` | Маска U-Net v2 |
| `/robocar/mppi/corridor` | `nav_msgs/msg/OccupancyGrid` | Локальный коридор |
| `/robocar/mppi/reference_path` | `nav_msgs/msg/Path` | Опорная траектория |
| `/robocar/mppi/candidate_cmd_vel` | `geometry_msgs/msg/TwistStamped` | Предложенная команда до защиты |
| `/camera/image_raw` | `sensor_msgs/msg/Image` | Изображение бортовой камеры `640×480 @ 15 Гц` (`Z = 103 мм`) |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | Параметры камеры (`HFOV = 115°`) |
| `/scan` | `sensor_msgs/msg/LaserScan` | Круговой скан лидара RPLIDAR C1 (`10 Гц`, `Z = 156 мм`) |
| `/odom` | `nav_msgs/msg/Odometry` | Одометрия дифференциального привода (`30 Гц`) |
| `/imu` | `sensor_msgs/msg/Imu` | Данные IMU (`50 Гц`) |
| `/clock` | `rosgraph_msgs/msg/Clock` | Время симуляции (`use_sim_time:=true`) |

Только для изолированной проверки привода в Gazebo при выключенных контроллерах. Прямая публикация обходит защиту MPPI.

```bash
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/TwistStamped \
  '{header: {frame_id: "base_link"}, twist: {linear: {x: 0.2}, angular: {z: 0.0}}}'
```

## Управление трассой в симуляторе

Утилита `sim_track_control` позволяет репетировать случайную жеребьёвку, светофор и шлагбаум:

```bash
# Светофор: переключить цвет или прогнать случайный цикл красный -> жёлтый -> зелёный
ros2 run referee_console sim_track_control light green
ros2 run referee_console sim_track_control light cycle

# Шлагбаум: опустить или поднять стрелу
ros2 run referee_console sim_track_control gate open
ros2 run referee_console sim_track_control gate close

# Расстановка стройки и занятой парковки (или случайная жеребьёвка)
ros2 run referee_console sim_track_control layout --first right --occupied left
ros2 run referee_console sim_track_control layout --random
```
