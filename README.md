# AutoRace 2026 · Базовый автопилот

## Запуск экспериментального U-Net MVP для команды

Эта инструкция относится к ветке `codex/neural-navigation` и запуску **в Gazebo на Linux**, а не на Orange Pi. Модель сегментирует разметку, а существующий контроллер использует её для движения. Это прототип: качество границ на поворотах и безопасность полного заезда ещё требуют проверки. Не запускайте одновременно другой контроллер движения.

На компьютере должны быть заранее установлены ROS 2 Lyrical, совместимый Gazebo Jetty с ROS-интеграцией, RViz, `rosdep`, `colcon`, Python и `python3-venv`. Нужны графический рабочий стол и доступ к GitHub; при закрытом репозитории сначала настройте доступ команды. Официальные инструкции: [ROS 2 Lyrical](https://docs.ros.org/en/lyrical/Installation.html), [интеграция ROS и Gazebo](https://gazebosim.org/docs/jetty/ros_installation/). Инициализируйте `rosdep`, если это ещё не сделано в системе.

Клонируйте репозиторий **непосредственно в корень отдельного workspace**: `run_unet.sh` ожидает `install/` рядом со скриптом. Веса v2 находятся в репозитории, отдельное обучение не требуется.

```bash
git clone --branch codex/neural-navigation https://github.com/Yukishidaa/Yukishidaa-AutoRace-2026-rossia.git autorace-neural
cd autorace-neural
source /opt/ros/lyrical/setup.bash
rosdep update
rosdep install --from-paths robot_description robot_bringup referee_console robocar_controller --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

Создайте окружение модели, используя системный Python той же версии, что и у установленного ROS. Доступ к системным пакетам нужен для `rclpy`, OpenCV и остальных зависимостей ROS. Ниже установлена CPU-версия PyTorch; скачивание требует интернета и свободного места.

```bash
mkdir -p recordings
python3 -m venv --system-site-packages recordings/.unet-env
recordings/.unet-env/bin/python -m pip install 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cpu
recordings/.unet-env/bin/python -c 'import torch, cv2, numpy, rclpy; print("torch:", torch.__version__)'
```

Если `venv` или `pip` отсутствуют, установите соответствующие системные пакеты Python и повторите шаг. Если импорт `rclpy` не работает, проверьте, что в этом терминале подключены ROS и `install/setup.bash` и что версия Python совпадает с версией ROS. Набор команд описывает текущую конфигурацию проекта; на чистом компьютере он пока отдельно не проверялся.

Из корня репозитория запустите симуляцию и контроллер:

```bash
./run_unet.sh
```

В другом терминале из того же каталога запустите управление трассой:

```bash
./control_track.sh
```

Подтвердите запуск цикла светофора клавишей Enter. Движение начинается после зелёного сигнала. Скрипт управления также предложит открыть шлагбаум; это не подтверждает автоматическое прохождение всех элементов трассы. Остановить запуск можно через Ctrl+C в первом терминале. Перед повторным запуском закройте предыдущую симуляцию.

Скрипт предпочитает локальные веса `recordings/road-unet-v2-yellow/road_unet.pt`, если они существуют; иначе использует сохранённый в Git `mvp/road_unet_v2.pt`. Записи заездов, датасеты и виртуальное окружение в репозиторий не входят. Состояние MVP и дальнейшие задачи описаны в [mvp/FUTURE_WORK.md](mvp/FUTURE_WORK.md).

---

Ветка `base` содержит автономный контроллер поверх симулятора AutoRace 2026. В нашем прогоне робот дождался зелёного сигнала, проехал неровности и зигзаг, объехал три блока стройки и дошёл до шлагбаума. Это сохранённая базовая версия для дальнейшей работы; исходная ветка `competition` не менялась.

**[Подробный README контроллера: устройство, параметры, отладка и ограничения](robocar_controller/README.md).**

## Что уже работает

- Ведение по жёлтой и белой разметке методом Pure Pursuit.
- Объезд трёх чередующихся блоков: камера замечает оранжевый блок, лидар уточняет его положение, а цель Pure Pursuit смещается внутри полосы.
- Ожидание зелёного сигнала бортовой камерой по флагу `wait_for_green:=true`.
- Остановка при устаревших данных камеры или лидара, потере разметки и близком препятствии.
- Отладочное изображение `/lane/debug_image`, камера с сопровождением робота в Gazebo и панель камеры в RViz.

Пока не реализованы остановка в зоне торможения, парковка, реакция на шлагбаум и остановка после финиша. Результат выше получен в симуляции; физический робот ещё требует проверки и калибровки.

## Быстрый запуск автопилота

После сборки workspace полный заезд со светофором запускается **одной командой** из корня репозитория:

```bash
./run_autorace.sh
```

Скрипт сам подключает ROS, запускает Gazebo и RViz, ждёт появления робота и запускает контроллер с `camera_timeout_s:=0.6` и `wait_for_green:=true`. Светофор и шлагбаум он не переключает. В новом мире изначально горит красный. Для управления трассой откройте второй терминал в корне репозитория и запустите:

```bash
./control_track.sh
```

На каждый вопрос ответьте `y` или `n`; Enter означает `y`. Скрипт предложит запустить цикл светофора, затем будет ждать вашей команды открыть шлагбаум. Через 15 секунд после открытия он закроет его автоматически. Время можно изменить, например: `./control_track.sh 25`. Оба скрипта сами подключают ROS workspace. Остановить заезд и закрыть процессы первого скрипта можно через Ctrl+C. Для нового заезда запустите `./run_autorace.sh` снова. Если симуляция уже работает, сначала остановите её.

Чтобы записать заезд, запустите `./run_autorace.sh --record`. Дождитесь сообщения `Controller is running` перед переключением светофора. Скрипт сохраняет камеру, отладочное изображение, лидар, IMU, одометрию и команды движения в `recordings/autorace_ДАТА_ВРЕМЯ/`. После `Ctrl+C` дождитесь сообщения `Saved recording` с путём к записи.

Ручной запуск и отладка отдельных компонентов описаны ниже.

После [сборки workspace](#сборка-и-запуск-ros-2-lyrical--gazebo-jetty) откройте отдельные терминалы. В **каждом** выполните `source /opt/ros/lyrical/setup.bash` и `source install/setup.bash` из корня workspace.

Первый терминал — симулятор:

```bash
ros2 launch robot_bringup autorace_2026.launch.py
```

Второй — контроллер для отладки проезда без ожидания светофора:

```bash
ros2 launch robocar_controller robocar_lane.launch.py camera_timeout_s:=0.6
```

Для полного старта по светофору поставьте робота в стартовый створ и запустите контроллер с `wait_for_green:=true`. Когда в отладке появится `WAIT_GREEN`, в отдельном терминале выполните `ros2 run referee_console sim_track_control light cycle`. Цикл сам включает красный перед жёлтым и зелёным; отдельная команда `light red` не обязательна. Нода тронется после зелёного. Все шаги и объяснение изображений есть в [README контроллера](robocar_controller/README.md).

## Симулятор трассы

Основа проекта — ROS 2 Lyrical и Gazebo Jetty. В симуляторе собраны модель дифференциального `robocar` (`279 × 220,5 мм`, колёса `Ø85 мм`, колея `193,8 мм`) и трасса `5,20 × 4,70 м` с неровностями, зигзагом, стройкой, парковкой и шлагбаумом.

![Трасса AutoRace 2026](AutoRace2026.webp)

## Состав пакетов

- `robot_description` — Xacro/URDF дифференциального `robocar` (`urdf/robocar.urdf.xacro`, `config/robocar_params.yaml`) с моделью камеры, RPLIDAR C1 (на высоте `156 мм`), IMU и дифференциального привода.
- `robot_bringup` — мир Gazebo `autorace_2026.sdf`, меши трассы и неровностей `620 × 75 × 12,5 мм`, конфигурация `ros_gz_bridge`, launch `autorace_2026.launch.py` и профиль RViz2.
- `referee_console` — адаптер `/cmd_vel` (`TwistStamped` → `Twist` с watchdog `0,35 с`) и пульт трассы `sim_track_control` (светофор, шлагбаум, случайная расстановка блоков и парковки).
- `robocar_controller` — базовый автопилот из ветки `base`: Pure Pursuit по разметке, объезд блоков, старт по светофору и защитные остановки. Подробное описание, запуск и отладка — в [README контроллера](robocar_controller/README.md).

## Сборка и запуск (ROS 2 Lyrical + Gazebo Jetty)

Для версии с автопилотом используйте ветку `base` этого репозитория.
`~/autorace_ws` ниже — пример имени workspace; можно выбрать другой каталог.

```bash
mkdir -p ~/autorace_ws/src
cd ~/autorace_ws/src
git clone --branch base https://github.com/Yukishidaa/Yukishidaa-AutoRace-2026-rossia.git my_robot
cd ~/autorace_ws
source /opt/ros/lyrical/setup.bash
rosdep install --from-paths src --ignore-src -r -i -y
colcon build --symlink-install
source install/setup.bash
cd src/my_robot
./run_autorace.sh
```

Если нужен только симулятор без автопилота, запустите Gazebo, мост топиков, адаптер команд и RViz2 вручную:

```bash
ros2 launch robot_bringup autorace_2026.launch.py
```

Чтобы отключить окно RViz2 или запустить Gazebo без GUI-окна (headless GPU rendering):

```bash
ros2 launch robot_bringup autorace_2026.launch.py rviz:=false
ros2 launch robot_bringup autorace_2026.launch.py rviz:=false gz_args:='-r -s --headless-rendering autorace_2026.sdf'
```

## Запуск в Docker (ROS 2 Lyrical + NVIDIA GPU)

С окнами Gazebo и RViz2 (из корня клонированного `my_robot` на Linux с X11 / XWayland и NVIDIA Container Toolkit):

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
| `/cmd_vel` | `geometry_msgs/msg/TwistStamped` | Вход команд управления (`|v| ≤ 0,40 м/с`, `|ω| ≤ 1,25 рад/с`) |
| `/camera/image_raw` | `sensor_msgs/msg/Image` | Изображение бортовой камеры `640×480 @ 15 Гц` (`Z = 103 мм`) |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | Параметры камеры (`HFOV = 115°`) |
| `/scan` | `sensor_msgs/msg/LaserScan` | Круговой скан лидара RPLIDAR C1 (`10 Гц`, `Z = 156 мм`) |
| `/odom` | `nav_msgs/msg/Odometry` | Одометрия дифференциального привода (`30 Гц`) |
| `/imu` | `sensor_msgs/msg/Imu` | Данные IMU (`50 Гц`) |
| `/clock` | `rosgraph_msgs/msg/Clock` | Время симуляции (`use_sim_time:=true`) |

Проверка движения одной командой из соседнего терминала:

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
