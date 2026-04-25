var app = angular.module('resumeMatcherApp', []);

app.controller('MainController', function($scope, $http) {
    $scope.jobDescription = "";
    $scope.results = [];
    $scope.history = [];
    $scope.loading = false;
    
    var API_BASE = "http://localhost:8000";

    $scope.matchResumes = function() {
        var fileInput = document.getElementById('resumeFiles');
        if (fileInput.files.length === 0) {
            alert("Please select at least one resume.");
            return;
        }

        $scope.loading = true;
        var formData = new FormData();
        formData.append("job_description", $scope.jobDescription);
        
        for (var i = 0; i < fileInput.files.length; i++) {
            formData.append("resumes", fileInput.files[i]);
        }

        $http.post(API_BASE + "/match", formData, {
            headers: { 'Content-Type': undefined },
            transformRequest: angular.identity
        }).then(function(response) {
            $scope.results = response.data;
            $scope.loading = false;
            $scope.fetchRecent();
        }, function(error) {
            console.error(error);
            alert("Error: " + (error.data ? error.data.detail : "Could not connect to backend"));
            $scope.loading = false;
        });
    };

    $scope.fetchRecent = function() {
        $http.get(API_BASE + "/results").then(function(response) {
            $scope.history = response.data;
        });
    };

    // Initial load
    $scope.fetchRecent();
});
