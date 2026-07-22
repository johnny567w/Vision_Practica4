#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <array>
#include <dirent.h>

// ---- MAC address: lee la primera interfaz no loopback en /sys/class/net ----
inline std::string getMacAddress() {
    static std::string cached;
    if (!cached.empty()) return cached;

    DIR* dir = opendir("/sys/class/net");
    if (!dir) return "desconocida";

    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string name = entry->d_name;
        if (name == "." || name == ".." || name == "lo") continue;

        std::ifstream f("/sys/class/net/" + name + "/address");
        std::string mac;
        if (f && std::getline(f, mac) && mac != "00:00:00:00:00:00") {
            cached = mac;
            closedir(dir);
            return cached;
        }
    }
    closedir(dir);
    cached = "desconocida";
    return cached;
}

// ---- VRAM: usa nvidia-smi ----
inline bool getGpuVram(int& usedMiB, int& totalMiB) {
    std::array<char, 256> buffer;
    std::string result;
    FILE* pipe = popen("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!pipe) return false;
    while (fgets(buffer.data(), buffer.size(), pipe) != nullptr) result += buffer.data();
    pclose(pipe);
    if (result.empty()) return false;

    std::istringstream iss(result);
    std::string usedStr, totalStr;
    if (std::getline(iss, usedStr, ',') && std::getline(iss, totalStr)) {
        usedMiB = std::stoi(usedStr);
        totalMiB = std::stoi(totalStr);
        return true;
    }
    return false;
}

// ---- RAM: lee /proc/meminfo ----
inline void getRamUsage(long& usedMiB, long& totalMiB) {
    std::ifstream f("/proc/meminfo");
    std::string key;
    long value;
    std::string unit;
    long total = 0, available = 0;
    while (f >> key >> value >> unit) {
        if (key == "MemTotal:") total = value;
        else if (key == "MemAvailable:") available = value;
    }
    totalMiB = total / 1024;
    usedMiB = (total - available) / 1024;
}

// ---- Overlay en pantalla ----
// Solo dispositivo + FPS, igual que el ejemplo de la Ilustracion 3 de la guia.
// VRAM, RAM y MAC address se muestran aparte con comandos reales de terminal
// (nvidia-smi, free -h, ip a) visibles durante la grabacion, no dibujados aqui.
inline void drawOverlay(cv::Mat& frame, const std::string& deviceLabel, double fps,
                         const std::vector<std::string>& extraLines = {}) {
    std::vector<std::string> lines;
    char buf[128];
    snprintf(buf, sizeof(buf), "Device: %s   FPS: %.1f", deviceLabel.c_str(), fps);
    lines.push_back(buf);
    for (const auto& l : extraLines) lines.push_back(l);

    int y = 25;
    for (const auto& line : lines) {
        cv::putText(frame, line, cv::Point(12, y), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
        cv::putText(frame, line, cv::Point(12, y), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
        y += 24;
    }
}
