
#include <opencv2/opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/cudaarithm.hpp>
#include <iostream>
#include <chrono>
#include <vector>
#include <numeric>

static cv::Mat toDisplay(const cv::Mat& gray) {
    cv::Mat bgr;
    cv::cvtColor(gray, bgr, cv::COLOR_GRAY2BGR);
    return bgr;
}

double procesarCPU(const cv::Mat& frame, cv::Mat& panel) {
    auto t0 = std::chrono::high_resolution_clock::now();

    cv::Mat gray, blur, kernel, morf, edges, eq;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, blur, cv::Size(5, 5), 1.5);
    kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::erode(blur, morf, kernel);
    cv::dilate(morf, morf, kernel);
    cv::Canny(morf, edges, 50, 150);
    cv::equalizeHist(gray, eq);

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<cv::Mat> row1 = {toDisplay(gray), toDisplay(blur)};
    std::vector<cv::Mat> row2 = {toDisplay(edges), toDisplay(eq)};
    cv::Mat r1, r2;
    cv::hconcat(row1, r1);
    cv::hconcat(row2, r2);
    cv::vconcat(r1, r2, panel);
    return ms;
}

// Pipeline GPU-only: una sola subida (upload) al inicio y una sola bajada
// (download) al final; todas las operaciones intermedias ocurren en la GPU
// (cv::cuda::GpuMat), sin ida y vuelta a CPU entre pasos.
double procesarGPU(const cv::Mat& frame, cv::Mat& panel,
                    cv::Ptr<cv::cuda::Filter>& gaussFilter,
                    cv::Ptr<cv::cuda::Filter>& erodeFilter,
                    cv::Ptr<cv::cuda::Filter>& dilateFilter,
                    cv::Ptr<cv::cuda::CannyEdgeDetector>& cannyDetector) {
    auto t0 = std::chrono::high_resolution_clock::now();

    cv::cuda::GpuMat d_frame, d_gray, d_blur, d_morf, d_edges, d_eq;

    d_frame.upload(frame);                                  // CPU o gpu
    cv::cuda::cvtColor(d_frame, d_gray, cv::COLOR_BGR2GRAY); // trasnformoa gris todo
    gaussFilter->apply(d_gray, d_blur);                      // GPU
    erodeFilter->apply(d_blur, d_morf);                      // GPU
    dilateFilter->apply(d_morf, d_morf);                     // GPU
    cannyDetector->detect(d_morf, d_edges);                  // GPU
    cv::cuda::equalizeHist(d_gray, d_eq);                    // GPU

    cv::Mat gray, blur, edges, eq;
    d_gray.download(gray);
    d_blur.download(blur);
    d_edges.download(edges);
    d_eq.download(eq);

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<cv::Mat> row1 = {toDisplay(gray), toDisplay(blur)};
    std::vector<cv::Mat> row2 = {toDisplay(edges), toDisplay(eq)};
    cv::Mat r1, r2;
    cv::hconcat(row1, r1);
    cv::hconcat(row2, r2);
    cv::vconcat(r1, r2, panel);
    return ms;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Uso: " << argv[0] << " <cpu|gpu> [fuente_video]" << std::endl;
        return 1;
    }
    std::string device = argv[1];
    std::string source = (argc > 2) ? argv[2] : "0";
    int maxFrames = (argc > 3) ? std::stoi(argv[3]) : -1;
    bool useGpu = (device == "gpu");

    cv::VideoCapture cap;
    if (source == "0") cap.open(0); else cap.open(source);
    if (!cap.isOpened()) {
        std::cerr << "No se pudo abrir la fuente de video: " << source << std::endl;
        return 1;
    }

    cv::Ptr<cv::cuda::Filter> gaussFilter, erodeFilter, dilateFilter;
    cv::Ptr<cv::cuda::CannyEdgeDetector> cannyDetector;
    if (useGpu) {
        gaussFilter = cv::cuda::createGaussianFilter(CV_8UC1, CV_8UC1, cv::Size(5, 5), 1.5);
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
        erodeFilter = cv::cuda::createMorphologyFilter(cv::MORPH_ERODE, CV_8UC1, kernel);
        dilateFilter = cv::cuda::createMorphologyFilter(cv::MORPH_DILATE, CV_8UC1, kernel);
        cannyDetector = cv::cuda::createCannyEdgeDetector(50, 150);
    }

    std::string winName = std::string("Parte 1C - ") + device;
    cv::namedWindow(winName, cv::WINDOW_NORMAL);

    cv::Mat frame, panel;
    std::vector<double> tiempos;
    int frameCount = 0;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        double ms = useGpu
            ? procesarGPU(frame, panel, gaussFilter, erodeFilter, dilateFilter, cannyDetector)
            : procesarCPU(frame, panel);

        frameCount++;
        if (frameCount > 10) tiempos.push_back(ms);

        cv::putText(panel, device + "  " + std::to_string(ms).substr(0, 5) + " ms/frame",
                    cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
        cv::imshow(winName, panel);

        if (frameCount % 60 == 0) {
            std::string fname = "captura_" + device + "_" + std::to_string(frameCount) + ".png";
            cv::imwrite(fname, panel);
            std::cout << "Guardado " << fname << std::endl;
        }

        int key = cv::waitKey(1) & 0xFF;
        if (key == 'q' || key == 27) break;
        if (maxFrames > 0 && frameCount >= maxFrames) break;
    }

    cap.release();
    cv::destroyAllWindows();

    if (!tiempos.empty()) {
        double avg = std::accumulate(tiempos.begin(), tiempos.end(), 0.0) / tiempos.size();
        double mn = *std::min_element(tiempos.begin(), tiempos.end());
        double mx = *std::max_element(tiempos.begin(), tiempos.end());
        std::cout << "\n=== Resumen (" << device << ") ===" << std::endl;
        std::cout << "Frames medidos: " << tiempos.size() << std::endl;
        std::cout << "Tiempo promedio: " << avg << " ms/frame" << std::endl;
        std::cout << "Tiempo min/max: " << mn << " / " << mx << " ms" << std::endl;
    }

    return 0;
}
